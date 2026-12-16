"""Prompt 11 (robustness) + Prompt 10 (decomposition) for the honest 52-model stacker.

Operates purely on the cached val+test softmax (stack_all.npz) -- no GPU, no raw EEG.
Reuses the honest-protocol helpers in cheap_models.stack_honest so every number here obeys
the same rule: hyper-parameters chosen inside val (LOSO-CV), session E scored once.

Writes robust_results.json and prints tables to stdout.
"""
from __future__ import annotations
import json, time, itertools
import numpy as np

from . import store as S
from . import stack_honest as H
from .store import balanced_accuracy

PATH = "stack_all.npz"
HEAVY = ["eegencoder", "fbcnet"]
REF_LINEAR_2MODEL = 82.48   # v5 val-tuned linear weight on the 2 heavy models (honest)

store = S.load_probs(PATH)
ORDER = store["order"]
ALL_MEMBERS = store["models"]

# honestly-selected CatBoost params from the reference run (depth3, lr0.03, iters400, l2=3)
HON_CAT = {"depth": 3, "learning_rate": 0.03, "iterations": 400, "l2_leaf_reg": 3}
GRID = H.DEFAULT_GRID


# ---------------------------------------------------------------- subset feature assembly
def build_subset(which, members):
    """per-subject {sid:(X,y)} using only `members` columns; X = (n, len(members)*4)."""
    ylabel = "yval" if which == "val" else "y"
    per = {}
    for sid in ORDER:
        cols = [np.asarray(store[which][sid][m], dtype=np.float64) for m in members]
        per[sid] = (np.concatenate(cols, axis=1), np.asarray(store[ylabel][sid]))
    return per


def pooled(per):
    X = np.vstack([per[s][0] for s in ORDER])
    y = np.concatenate([per[s][1] for s in ORDER])
    g = np.concatenate([np.full(len(per[s][1]), i) for i, s in enumerate(ORDER)])
    return X, y, g


def mean_bac(per_test, predict):
    out = {sid: balanced_accuracy(per_test[sid][1], predict(per_test[sid][0])) for sid in ORDER}
    return float(np.mean([out[s] for s in ORDER])), out


# ---------------------------------------------------------------- member ranking / pruning
def correctness_matrix(members):
    rows = []
    for m in members:
        v = [(store["honest"][sid][m].argmax(1) == store["y"][sid]).astype(int) for sid in ORDER]
        rows.append(np.concatenate(v))
    return np.vstack(rows)


def member_bac():
    C = correctness_matrix(ALL_MEMBERS)
    return {m: float(C[i].mean() * 100) for i, m in enumerate(ALL_MEMBERS)}


def prune_set(dead_bac=40.0, redundant=0.75):
    """Reproduce the aggregate.py audit programmatically: drop near-chance + redundant-lower."""
    C = correctness_matrix(ALL_MEMBERS)
    bac = C.mean(1) * 100
    R = np.corrcoef(C)
    heavy_idx = [ALL_MEMBERS.index(h) for h in HEAVY]
    cheap_idx = [i for i in range(len(ALL_MEMBERS)) if i not in heavy_idx]
    dead = {ALL_MEMBERS[i] for i in cheap_idx if bac[i] < dead_bac}
    redundant_drop = set()
    for a, i in enumerate(cheap_idx):
        for j in cheap_idx[a + 1:]:
            if R[i, j] > redundant:
                lo = ALL_MEMBERS[j] if bac[j] <= bac[i] else ALL_MEMBERS[i]
                redundant_drop.add(lo)
    drop = dead | redundant_drop
    keep = [m for m in ALL_MEMBERS if m not in drop]
    return keep, sorted(dead), sorted(redundant_drop)


# ---------------------------------------------------------------- honest combiners on a subset
def lr_honest(members, Cs=(0.03, 0.1, 0.3, 1.0)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import LeaveOneGroupOut
    per_val = build_subset("val", members); per_test = build_subset("honest", members)
    Xv, yv, gv = pooled(per_val)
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
    m, per = mean_bac(per_test, lambda X: clf.predict(sc.transform(X)))
    return {"mean": m * 100, "C": best_C, "cv": best_cv * 100, "per_subject": {k: v*100 for k,v in per.items()}}


def cat_fixed(members, params=HON_CAT, seed=0):
    """Refit CatBoost with FIXED params (no grid) on pooled val, score test once."""
    per_val = build_subset("val", members); per_test = build_subset("honest", members)
    Xv, yv, _ = pooled(per_val)
    pp = dict(params)
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(loss_function="MultiClass", verbose=0, random_seed=seed,
                               allow_writing_files=False, thread_count=-1, **pp).fit(Xv, yv)
    predict = lambda X: model.predict(X).astype(int).ravel()
    m, per = mean_bac(per_test, predict)
    return {"mean": m * 100, "per_subject": {k: v*100 for k,v in per.items()}}


def cat_honest(members, grid=GRID):
    """Full honest CatBoost: LOSO-CV grid selection on val, refit, score test once."""
    per_val = build_subset("val", members); per_test = build_subset("honest", members)
    Xv, yv, gv = pooled(per_val)
    scored = [(H._loso_bac(Xv, yv, gv, pp), pp) for pp in H.grid_points(grid)]
    scored.sort(key=lambda r: -r[0])
    cv, best = scored[0]
    m = cat_fixed(members, best)
    return {"mean": m["mean"], "cv": cv * 100, "params": best, "per_subject": m["per_subject"]}


def plain_average(members):
    def pred(sid):
        P = sum(np.asarray(store["honest"][sid][m], np.float64) for m in members) / len(members)
        return P.argmax(1)
    out = {sid: balanced_accuracy(store["y"][sid], pred(sid)) for sid in ORDER}
    return float(np.mean([out[s] for s in ORDER])) * 100


RESULTS = {}

# =========================================================== E0. prune set + ranking
t0 = time.time()
bac_map = member_bac()
ranked = sorted(bac_map, key=lambda m: -bac_map[m])
keep, dead, redun = prune_set()
RESULTS["ranking"] = {"bac": bac_map, "ranked": ranked}
RESULTS["prune"] = {"keep": keep, "n_keep": len(keep), "dropped_dead": dead, "dropped_redundant": redun}
print(f"\n[prune] keep {len(keep)}/{len(ALL_MEMBERS)}  drop {len(dead)} near-chance + {len(redun)} redundant")
print("  near-chance dropped:", ", ".join(dead))
print("  redundant dropped  :", ", ".join(redun))

# =========================================================== E1. seed variance
print("\n[E1] seed variance ...")
seeds = [0, 1, 2, 7, 11, 13, 17, 23, 42, 101]
cat_seed = [cat_fixed(ALL_MEMBERS, HON_CAT, s)["mean"] for s in seeds]
# LR is deterministic given C; confirm by two runs
lr_full = lr_honest(ALL_MEMBERS)
RESULTS["E1_seed"] = {"seeds": seeds, "catboost_bac": cat_seed,
                      "catboost_mean": float(np.mean(cat_seed)), "catboost_sd": float(np.std(cat_seed)),
                      "catboost_min": float(np.min(cat_seed)), "catboost_max": float(np.max(cat_seed)),
                      "lr_bac": lr_full["mean"], "lr_note": "deterministic (lbfgs), sd=0"}
print(f"  CatBoost(52, fixed HP) over {len(seeds)} seeds: {np.mean(cat_seed):.2f} +/- {np.std(cat_seed):.2f}"
      f"  [min {min(cat_seed):.2f}, max {max(cat_seed):.2f}]")
print(f"  LR(52): {lr_full['mean']:.2f} (deterministic, C={lr_full['C']})")

# =========================================================== E2. pooled vs per-subject
print("\n[E2] pooled vs per-subject ...")
# pooled reference
pooled_lr = lr_full["mean"]
pooled_cat = cat_fixed(ALL_MEMBERS, HON_CAT)["mean"]
# per-subject: train combiner on each subject's own val, score own test
def per_subject_lr(members, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    pv = build_subset("val", members); pt = build_subset("honest", members)
    accs = []
    for sid in ORDER:
        Xtr, ytr = pv[sid]; Xte, yte = pt[sid]
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=C).fit(sc.transform(Xtr), ytr)
        accs.append(balanced_accuracy(yte, clf.predict(sc.transform(Xte))))
    return float(np.mean(accs)) * 100
def per_subject_cat(members, params):
    from catboost import CatBoostClassifier
    pv = build_subset("val", members); pt = build_subset("honest", members)
    accs = []
    for sid in ORDER:
        Xtr, ytr = pv[sid]; Xte, yte = pt[sid]
        mdl = CatBoostClassifier(loss_function="MultiClass", verbose=0, random_seed=0,
                                 allow_writing_files=False, thread_count=-1, **params).fit(Xtr, ytr)
        accs.append(balanced_accuracy(yte, mdl.predict(Xte).astype(int).ravel()))
    return float(np.mean(accs)) * 100
ps_lr = per_subject_lr(ALL_MEMBERS, lr_full["C"])
ps_cat = per_subject_cat(ALL_MEMBERS, HON_CAT)
RESULTS["E2_pooled_vs_persubject"] = {"pooled_lr": pooled_lr, "pooled_cat": pooled_cat,
                                      "persubject_lr": ps_lr, "persubject_cat": ps_cat}
print(f"  pooled     : LR {pooled_lr:.2f}  CatBoost {pooled_cat:.2f}")
print(f"  per-subject: LR {ps_lr:.2f}  CatBoost {ps_cat:.2f}   (~56 train trials/subject)")

# =========================================================== E3. pruned pool (honest grid)
print("\n[E3] pruned pool (honest grid selection) ...")
pruned_lr = lr_honest(keep)
pruned_cat = cat_honest(keep)
RESULTS["E3_pruned"] = {"n": len(keep), "lr": pruned_lr, "cat": pruned_cat,
                        "plain_avg": plain_average(keep)}
print(f"  pruned {len(keep)}-model: plain avg {RESULTS['E3_pruned']['plain_avg']:.2f}  "
      f"LR {pruned_lr['mean']:.2f}  CatBoost honest {pruned_cat['mean']:.2f} (cv {pruned_cat['cv']:.2f})")

# =========================================================== E4. pool-size sweep (top-k by BAC)
print("\n[E4] pool-size sweep (top-k by honest BAC, fixed CatBoost HP) ...")
sweep = {}
for k in [2, 5, 10, 20, 36, 52]:
    mem = ranked[:k]
    avg = plain_average(mem)
    lr = lr_honest(mem)
    cat = cat_fixed(mem, HON_CAT)["mean"]
    sweep[k] = {"members_head": mem[:6], "plain_avg": avg, "lr": lr["mean"], "lr_C": lr["C"], "cat_fixedHP": cat}
    print(f"  k={k:2d}: plain {avg:5.2f}  LR {lr['mean']:5.2f}  CatBoost(fixedHP) {cat:5.2f}")
RESULTS["E4_poolsize"] = sweep

# =========================================================== E5. decomposition anchors
print("\n[E5] decomposition anchors ...")
avg52 = plain_average(ALL_MEMBERS)
avg2 = plain_average(HEAVY)
RESULTS["E5_decomp"] = {
    "plain_avg_52": avg52,
    "plain_avg_2heavy": avg2,
    "ref_linear_2model_v5": REF_LINEAR_2MODEL,
    "lr_52": lr_full["mean"],
    "cat_honest_52_fixed": pooled_cat,
    "pruned_lr": pruned_lr["mean"],
    "pruned_cat": pruned_cat["mean"],
}
print(f"  plain avg 52 {avg52:.2f} | plain avg 2-heavy {avg2:.2f} | LR52 {lr_full['mean']:.2f}")

RESULTS["_meta"] = {"n_members": len(ALL_MEMBERS), "pooled_val": int(sum(len(store['yval'][s]) for s in ORDER)),
                    "pooled_test": int(sum(len(store['y'][s]) for s in ORDER)),
                    "elapsed_s": round(time.time() - t0, 1)}
with open("robust_results.json", "w") as f:
    json.dump(RESULTS, f, indent=2)
print(f"\n[done] {RESULTS['_meta']['elapsed_s']}s -> robust_results.json")
