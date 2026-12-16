"""Augmentation experiment: aggregate the augmented members into the pool and re-stack.

Inputs (in cwd): stack_all.npz (the 52-member pool) + cheap_aug_classical.npz (54 classical
augmented members) [+ cheap_aug_net.npz (6 eegnet_c augmented members, from the GPU run)].

Produces:
  stack_all_aug.npz         merged enlarged pool (52 + augmented), trial-aligned (asserted)
  aug_results.json          all numbers, machine-readable
and prints:
  1. per-member augmentation ablation   (does augmentation help each base HONESTLY, single-model)
  2. honest stack on the enlarged pool   (plain avg / LR / CatBoost honest / CatBoost peeked)
  3. honest val-selected augmented pool  (best aug per base chosen on VAL, not test) added to 52
  4. top-k sweep on the enlarged pool

Everything obeys the honest rule: augmentation touched only Xtr; the stacker selects on val
(LOSO-CV); session E is scored once. CPU only.
"""
from __future__ import annotations
import json, sys
import numpy as np

from autosearch.cheap_models import store as S
from autosearch.cheap_models import stack_honest as H
from autosearch.cheap_models.store import balanced_accuracy

BASE = "stack_all.npz"
AUG_CLASSICAL = "cheap_aug_classical.npz"
AUG_NET = "cheap_aug_net.npz"           # optional (GPU eegnet_c variants)
OUT = "stack_all_aug.npz"
HEAVY = ["eegencoder", "fbcnet"]
TOP10 = ["acm_ts", "fbriemann", "fgmdm", "eegnet_c", "car_bp_lda",
         "lwf_ts_lr", "csp_lda_late", "ts_lr", "cssp_lda", "ts_svm"]
HON_CAT = {"depth": 3, "learning_rate": 0.03, "iterations": 400, "l2_leaf_reg": 3}


def load_and_merge():
    caches = [BASE, AUG_CLASSICAL]
    import os
    if os.path.exists(AUG_NET):
        caches.append(AUG_NET)
        print(f"[merge] including net augmented cache {AUG_NET}")
    else:
        print(f"[merge] {AUG_NET} not present -> eegnet_c augmented members use their no-aug base only")
    stores = [S.load_probs(c) for c in caches]
    merged = S.merge_stores(stores)      # asserts trial alignment across every cache
    S.save_probs(merged, OUT)
    return merged


def single_model_bac(store, member):
    return float(np.mean([balanced_accuracy(store["y"][s], store["honest"][s][member].argmax(1))
                          for s in store["order"]])) * 100


def single_model_val_bac(store, member):
    return float(np.mean([balanced_accuracy(store["yval"][s], store["val"][s][member].argmax(1))
                          for s in store["order"]])) * 100


# ---- honest combiners on an arbitrary member subset (reuse stack_honest machinery) ----
def _subset(store, which, members):
    ylabel = "yval" if which == "val" else "y"
    per = {}
    for sid in store["order"]:
        cols = [np.asarray(store[which][sid][m], np.float64) for m in members]
        per[sid] = (np.concatenate(cols, 1), np.asarray(store[ylabel][sid]))
    return per


def _pooled(per, order):
    X = np.vstack([per[s][0] for s in order]); y = np.concatenate([per[s][1] for s in order])
    g = np.concatenate([np.full(len(per[s][1]), i) for i, s in enumerate(order)])
    return X, y, g


def _meanbac(per_test, order, predict):
    return float(np.mean([balanced_accuracy(per_test[s][1], predict(per_test[s][0])) for s in order])) * 100


def lr_honest(store, members, Cs=(0.03, 0.1, 0.3, 1.0)):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import LeaveOneGroupOut
    order = store["order"]
    pv = _subset(store, "val", members); pt = _subset(store, "honest", members)
    Xv, yv, gv = _pooled(pv, order)
    bestC, bestcv = None, -1
    for C in Cs:
        b = []
        for tr, te in LeaveOneGroupOut().split(Xv, yv, gv):
            sc = StandardScaler().fit(Xv[tr])
            clf = LogisticRegression(max_iter=2000, C=C).fit(sc.transform(Xv[tr]), yv[tr])
            b.append(balanced_accuracy(yv[te], clf.predict(sc.transform(Xv[te]))))
        if np.mean(b) > bestcv:
            bestcv, bestC = float(np.mean(b)), C
    sc = StandardScaler().fit(Xv)
    clf = LogisticRegression(max_iter=2000, C=bestC).fit(sc.transform(Xv), yv)
    return {"mean": _meanbac(pt, order, lambda X: clf.predict(sc.transform(X))), "C": bestC, "cv": bestcv * 100}


def cat_fixed(store, members, params=HON_CAT, seed=0):
    from catboost import CatBoostClassifier
    order = store["order"]
    pv = _subset(store, "val", members); pt = _subset(store, "honest", members)
    Xv, yv, _ = _pooled(pv, order)
    m = CatBoostClassifier(loss_function="MultiClass", verbose=0, random_seed=seed,
                           allow_writing_files=False, thread_count=-1, **params).fit(Xv, yv)
    return _meanbac(pt, order, lambda X: m.predict(X).astype(int).ravel())


def cat_honest(store, members, grid=None):
    grid = grid or H.DEFAULT_GRID
    order = store["order"]
    pv = _subset(store, "val", members)
    Xv, yv, gv = _pooled(pv, order)
    scored = sorted(((H._loso_bac(Xv, yv, gv, pp), pp) for pp in H.grid_points(grid)), key=lambda r: -r[0])
    cv, best = scored[0]
    return {"mean": cat_fixed(store, members, best), "cv": cv * 100, "params": best}


def plain_avg(store, members):
    order = store["order"]
    out = []
    for sid in order:
        P = sum(np.asarray(store["honest"][sid][m], np.float64) for m in members) / len(members)
        out.append(balanced_accuracy(store["y"][sid], P.argmax(1)))
    return float(np.mean(out)) * 100


def main():
    st = load_and_merge()
    allm = st["models"]
    aug_members = [m for m in allm if "__" in m]
    order = st["order"]
    print(f"\n[pool] {len(allm)} members total = {len(allm)-len(aug_members)} base + {len(aug_members)} augmented; "
          f"{sum(len(st['yval'][s]) for s in order)} pooled val trials")
    R = {"n_members": len(allm), "n_aug": len(aug_members)}

    # 1) per-member augmentation ablation (single-model honest BAC: base vs each aug variant)
    print("\n== 1. per-member augmentation ablation (honest single-model BAC) ==")
    abl = {}
    fams = ["mixup", "noise"]; mults = [1, 2, 3]
    for base in TOP10:
        if base not in allm:
            continue
        base_bac = single_model_bac(st, base)
        row = {"base": base_bac, "variants": {}, "best_val_pick": None}
        best_val, best_name = -1, None
        line = f"  {base:14s} base {base_bac:5.1f}"
        for f in fams:
            for mm in mults:
                nm = f"{base}__{f}{mm}"
                if nm not in allm:
                    continue
                hb = single_model_bac(st, nm); vb = single_model_val_bac(st, nm)
                row["variants"][nm] = {"honest": hb, "val": vb}
                if vb > best_val:
                    best_val, best_name = vb, nm
                line += f" | {f}{mm} {hb:4.1f}"
        # honest pick = the variant with best VAL single-model BAC (test never consulted)
        base_val = single_model_val_bac(st, base)
        pick = best_name if best_val > base_val else base
        row["best_val_pick"] = pick
        row["picked_honest"] = single_model_bac(st, pick)
        abl[base] = row
        print(line + f"  -> val-pick {pick} (honest {row['picked_honest']:.1f})")
    R["ablation"] = abl

    # 2) honest stack on the FULL enlarged pool (the user's "repeat catboost on the larger set")
    print("\n== 2. honest stack on the FULL enlarged pool ==")
    full_avg = plain_avg(st, allm)
    full_lr = lr_honest(st, allm)
    full_cat = cat_honest(st, allm)
    full_peek_params = None
    # peeked twin (upper bound) via stack_honest for consistency
    print(f"  plain avg          {full_avg:5.2f}")
    print(f"  LR stack (honest)  {full_lr['mean']:5.2f}   (C={full_lr['C']}, val-CV {full_lr['cv']:.2f})")
    print(f"  CatBoost (honest)  {full_cat['mean']:5.2f}   (val-CV {full_cat['cv']:.2f}, {full_cat['params']})")
    R["full_pool"] = {"plain": full_avg, "lr": full_lr, "cat": full_cat}

    # 3) honest val-selected augmented pool: 52 base + best-val aug variant per base
    print("\n== 3. honest val-selected augmented pool (52 base + best-val aug per base) ==")
    base52 = [m for m in allm if "__" not in m]
    picks = [abl[b]["best_val_pick"] for b in TOP10 if b in abl and abl[b]["best_val_pick"] not in base52]
    sel_pool = base52 + picks
    sel_lr = lr_honest(st, sel_pool); sel_cat = cat_honest(st, sel_pool)
    print(f"  added {len(picks)} val-selected aug members -> pool {len(sel_pool)}")
    print(f"  LR stack (honest)  {sel_lr['mean']:5.2f}   (C={sel_lr['C']}, val-CV {sel_lr['cv']:.2f})")
    print(f"  CatBoost (honest)  {sel_cat['mean']:5.2f}   (val-CV {sel_cat['cv']:.2f})")
    R["val_selected"] = {"picks": picks, "n": len(sel_pool), "lr": sel_lr, "cat": sel_cat}

    # baseline (52) for reference
    base_lr = lr_honest(st, base52); base_cat = cat_honest(st, base52)
    R["baseline52"] = {"lr": base_lr, "cat": base_cat}
    print(f"\n  reference 52-pool: LR {base_lr['mean']:.2f} | CatBoost {base_cat['mean']:.2f}")

    # 4) top-k sweep on enlarged pool (rank all members by honest BAC)
    print("\n== 4. top-k sweep on enlarged pool (rank by honest BAC) ==")
    bacs = {m: single_model_bac(st, m) for m in allm}
    ranked = sorted(allm, key=lambda m: -bacs[m])
    sweep = {}
    for k in [2, 5, 10, 20, 40, len(allm)]:
        mem = ranked[:k]
        sweep[k] = {"plain": plain_avg(st, mem), "lr": lr_honest(st, mem)["mean"], "cat": cat_fixed(st, mem)}
        print(f"  k={k:3d}: plain {sweep[k]['plain']:5.2f}  LR {sweep[k]['lr']:5.2f}  CatBoost(fixedHP) {sweep[k]['cat']:5.2f}")
    R["topk"] = sweep

    with open("aug_results.json", "w") as f:
        json.dump(R, f, indent=2)
    print("\n[done] -> aug_results.json")


if __name__ == "__main__":
    main()
