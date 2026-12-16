"""Honest CatBoost stacker over the aggregated member pool (Prompt 9).

Reads the merged cache (stack_all.npz): every member's VALIDATION + TEST softmax, trial-aligned.
Each trial becomes a feature vector = all members' softmax concatenated (M members x 4 classes).

The stacker is a NEW, more expressive test-selection layer than the linear weight in
ensemble_honest.py. To keep it honest we mirror that file's discipline:

  HONEST CatBoost:
    * features are members' softmax on the VAL slice of session T;
    * CatBoost hyper-parameters are chosen by leave-one-subject-out CV *inside val*
      (the test set is never consulted);
    * the chosen model is refit on all val and scores session E exactly ONCE.
  PEEKED CatBoost (for the inflation gap):
    * same grid, but the hyper-parameters are chosen to maximise TEST BAC directly.
  Baselines (both honest — no test peek):
    * plain average of all members' softmax;
    * a multinomial logistic-regression stacker (its C chosen by the same LOSO-CV on val).

Metric: mean over the 9 subjects of per-subject balanced accuracy (BAC) on session E — the
same metric as the peeked 88.12 / honest 82.48 numbers, so the rows are comparable.

Feature importances from the honest CatBoost are aggregated per member (summed over its 4
class columns) to report which members the stacker actually uses.

CPU-only. Usage (from desktop_handoff):
    python -m autosearch.cheap_models.stack_honest --probs stack_all.npz
"""
from __future__ import annotations
import argparse
import numpy as np

from . import store as S
from .store import balanced_accuracy


# --------------------------------------------------------------- feature assembly
def build_features(store, which):
    """Return per-subject {sid: (X, y)} where X is (n_trials, M*4) member softmax, plus the
    flat member->column mapping. `which` is 'val' or 'honest' (honest = test softmax)."""
    models = store["models"]
    ylabel = "yval" if which == "val" else "y"
    per = {}
    for sid in store["order"]:
        cols = [np.asarray(store[which][sid][m], dtype=np.float64) for m in models]
        per[sid] = (np.concatenate(cols, axis=1), np.asarray(store[ylabel][sid]))
    return per, models


def pooled(per, order):
    X = np.vstack([per[s][0] for s in order])
    y = np.concatenate([per[s][1] for s in order])
    groups = np.concatenate([np.full(len(per[s][1]), i) for i, s in enumerate(order)])
    return X, y, groups


def mean_subject_bac(per_test, order, predict):
    """predict: X -> class preds. Returns (mean BAC over subjects, {sid: bac})."""
    out = {}
    for sid in order:
        X, y = per_test[sid]
        out[sid] = balanced_accuracy(y, predict(X))
    return float(np.mean([out[s] for s in order])), out


# --------------------------------------------------------------- CatBoost helpers
def _cat(params):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(loss_function="MultiClass", verbose=0, random_seed=0,
                              allow_writing_files=False, thread_count=-1, **params)


def _loso_bac(Xv, yv, gv, params):
    """Leave-one-subject-out CV BAC on val for one hyper-parameter set (test never seen)."""
    from sklearn.model_selection import LeaveOneGroupOut
    bacs = []
    for tr, te in LeaveOneGroupOut().split(Xv, yv, gv):
        m = _cat(params).fit(Xv[tr], yv[tr])
        bacs.append(balanced_accuracy(yv[te], m.predict(Xv[te]).astype(int).ravel()))
    return float(np.mean(bacs))


def grid_points(grid):
    import itertools
    keys = list(grid)
    for combo in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, combo))


# --------------------------------------------------------------- main procedures
def honest_catboost(per_val, per_test, order, grid):
    Xv, yv, gv = pooled(per_val, order)
    scored = [( _loso_bac(Xv, yv, gv, pp), pp) for pp in grid_points(grid)]
    scored.sort(key=lambda r: -r[0])
    cv_bac, best = scored[0]
    model = _cat(best).fit(Xv, yv)
    predict = lambda X: model.predict(X).astype(int).ravel()
    mean_bac, per_sub = mean_subject_bac(per_test, order, predict)
    return {"cv_bac": cv_bac, "params": best, "mean": mean_bac, "per_subject": per_sub,
            "model": model, "all_scores": scored}


def peeked_catboost(per_val, per_test, order, grid):
    """Choose hyper-parameters to maximise TEST BAC directly (the inflation upper bound)."""
    Xv, yv, _ = pooled(per_val, order)
    best = None
    for pp in grid_points(grid):
        model = _cat(pp).fit(Xv, yv)
        predict = lambda X, m=model: m.predict(X).astype(int).ravel()
        mean_bac, per_sub = mean_subject_bac(per_test, order, predict)
        if best is None or mean_bac > best["mean"]:
            best = {"params": pp, "mean": mean_bac, "per_subject": per_sub}
    return best


def average_baseline(store, per_test, order):
    models = store["models"]
    def predict_for(sid):
        P = sum(np.asarray(store["honest"][sid][m], dtype=np.float64) for m in models) / len(models)
        return P.argmax(1)
    out = {sid: balanced_accuracy(store["y"][sid], predict_for(sid)) for sid in order}
    return float(np.mean([out[s] for s in order])), out


def lr_baseline(per_val, per_test, order, Cs=(0.03, 0.1, 0.3, 1.0)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import LeaveOneGroupOut
    Xv, yv, gv = pooled(per_val, order)
    best_C, best_cv = None, -1
    for C in Cs:
        bacs = []
        for tr, te in LeaveOneGroupOut().split(Xv, yv, gv):
            sc = StandardScaler().fit(Xv[tr])
            clf = LogisticRegression(max_iter=2000, C=C).fit(sc.transform(Xv[tr]), yv[tr])
            bacs.append(balanced_accuracy(yv[te], clf.predict(sc.transform(Xv[te]))))
        if np.mean(bacs) > best_cv:
            best_cv, best_C = float(np.mean(bacs)), C
    sc = StandardScaler().fit(Xv)
    clf = LogisticRegression(max_iter=2000, C=best_C).fit(sc.transform(Xv), yv)
    predict = lambda X: clf.predict(sc.transform(X))
    mean_bac, per_sub = mean_subject_bac(per_test, order, predict)
    return {"C": best_C, "cv_bac": best_cv, "mean": mean_bac, "per_subject": per_sub}


def member_importance(model, models):
    imp = np.asarray(model.get_feature_importance())
    per = {m: float(imp[i * 4:(i + 1) * 4].sum()) for i, m in enumerate(models)}
    return dict(sorted(per.items(), key=lambda kv: -kv[1]))


DEFAULT_GRID = {"depth": [3, 4], "learning_rate": [0.03, 0.1], "iterations": [400], "l2_leaf_reg": [3]}


def run(path, grid=None, reference=82.48):
    grid = grid or DEFAULT_GRID
    store = S.load_probs(path)
    order = store["order"]
    per_val, models = build_features(store, "val")
    per_test, _ = build_features(store, "honest")
    print(f"[stack_honest] {len(models)} members, {sum(len(per_val[s][1]) for s in order)} pooled "
          f"val trials, {len(order)} subjects")

    avg_mean, avg_sub = average_baseline(store, per_test, order)
    lr = lr_baseline(per_val, per_test, order)
    hon = honest_catboost(per_val, per_test, order, grid)
    peek = peeked_catboost(per_val, per_test, order, grid)

    print("\n================ DECOMPOSITION (mean per-subject BAC on session E) ================")
    print(f"  plain average (honest)             {avg_mean*100:6.2f}%")
    print(f"  logistic-regression stack (honest) {lr['mean']*100:6.2f}%   (C={lr['C']}, val-CV {lr['cv_bac']*100:.2f}%)")
    print(f"  CatBoost stack (HONEST)            {hon['mean']*100:6.2f}%   (val-CV {hon['cv_bac']*100:.2f}%, params {hon['params']})")
    print(f"  CatBoost stack (PEEKED on test)    {peek['mean']*100:6.2f}%   (params {peek['params']})")
    print(f"  inflation from stacker config-peek {(peek['mean']-hon['mean'])*100:+6.2f} pts")
    if reference is not None:
        print(f"  reference: prior 2-model linear honest = {reference:.2f}%  "
              f"(delta {hon['mean']*100-reference:+.2f})")

    print("\n  per-subject (honest CatBoost):",
          " ".join(f"{s}:{hon['per_subject'][s]*100:.1f}" for s in order))

    imp = member_importance(hon["model"], models)
    nz = [m for m, v in imp.items() if v > 0]
    print(f"\n  CatBoost used {len(nz)}/{len(models)} members (non-zero importance).")
    print("  top 15 members by importance:")
    for m, v in list(imp.items())[:15]:
        print(f"    {m:20s} {v:6.2f}")
    zero = [m for m, v in imp.items() if v == 0]
    if zero:
        print(f"  zero-importance members ({len(zero)}): {', '.join(zero)}")
    return {"average": avg_mean, "lr": lr, "honest": hon, "peeked": peek, "importance": imp}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Honest CatBoost stacker over the member pool.")
    ap.add_argument("--probs", default="stack_all.npz", help="merged member cache (from aggregate.py)")
    ap.add_argument("--reference", type=float, default=82.48, help="prior honest number to compare against")
    args = ap.parse_args(argv)
    run(args.probs, reference=args.reference)


if __name__ == "__main__":
    main()
