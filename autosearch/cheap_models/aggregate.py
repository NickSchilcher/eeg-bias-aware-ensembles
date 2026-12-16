"""Aggregate all member caches into one aligned store + decorrelation / redundancy audit.

Merges the six cheap-batch caches and the heavy-model cache (ens_honest_t40.npz) into a
single `.npz` with every member's val + test softmax, trial-aligned across members (the
alignment is asserted, not assumed). That merged cache is the single input to the honest
CatBoost stacker (stack_honest.py, next step).

The audit reports, from honest (best-val-epoch) test predictions pooled across subjects:
  * honest BAC per member;
  * near-chance members (BAC below --dead-bac) — candidates to drop;
  * redundant member pairs (correctness-correlation above --redundant) — near-duplicates;
  * diversity summary (mean pairwise correlation; mean correlation to the heavy models).

Usage (from desktop_handoff):
  python -m autosearch.cheap_models.aggregate \
      --caches cheap_batchA.npz cheap_batchB.npz cheap_batchC.npz cheap_batchD.npz \
               cheap_batchE.npz cheap_batchF.npz ens_honest_t40.npz \
      --out stack_all.npz
"""
from __future__ import annotations
import argparse
import numpy as np

from . import store as S


def correctness_matrix(store):
    """(M, N_pooled) 0/1 correctness of each member's honest test prediction, pooled over subjects."""
    names = store["models"]
    rows = []
    for m in names:
        v = [(store["honest"][sid][m].argmax(1) == store["y"][sid]).astype(int) for sid in store["order"]]
        rows.append(np.concatenate(v))
    return names, np.vstack(rows)


def audit(store, heavy_names, dead_bac=40.0, redundant=0.75):
    names, C = correctness_matrix(store)
    bac = C.mean(1) * 100.0
    R = np.corrcoef(C)
    heavy_idx = [names.index(h) for h in heavy_names if h in names]
    cheap_idx = [i for i in range(len(names)) if i not in heavy_idx]

    order = np.argsort(-bac)
    print(f"\n=== Aggregated pool: {len(names)} members "
          f"({len(cheap_idx)} cheap + {len(heavy_idx)} heavy), {C.shape[1]} pooled test trials ===")

    print("\n-- honest BAC (ranked) --")
    for r, i in enumerate(order, 1):
        tag = "  [heavy]" if i in heavy_idx else ""
        vh = np.mean([R[i, h] for h in heavy_idx]) if heavy_idx else float("nan")
        print(f"  {r:2d}. {names[i]:20s} {bac[i]:5.1f}%   vs-heavies={vh:.3f}{tag}")

    dead = [names[i] for i in cheap_idx if bac[i] < dead_bac]
    print(f"\n-- near-chance members (BAC < {dead_bac:.0f}%): {len(dead)} --")
    print("  " + (", ".join(dead) if dead else "(none)"))

    print(f"\n-- redundant cheap pairs (correctness corr > {redundant:.2f}) --")
    pairs = []
    for a_pos, i in enumerate(cheap_idx):
        for j in cheap_idx[a_pos + 1:]:
            if R[i, j] > redundant:
                pairs.append((R[i, j], names[i], bac[i], names[j], bac[j]))
    pairs.sort(reverse=True)
    if pairs:
        for c, ni, bi, nj, bj in pairs:
            lo = nj if bj <= bi else ni
            print(f"  {ni} ({bi:.1f}) ~ {nj} ({bj:.1f})   corr={c:.2f}   -> drop candidate: {lo}")
    else:
        print("  (no cheap pairs above threshold)")

    # diversity
    cc = R[np.ix_(cheap_idx, cheap_idx)]
    iu = np.triu_indices(len(cheap_idx), k=1)
    mean_pair = cc[iu].mean()
    mean_vs_heavy = np.mean([[R[i, h] for h in heavy_idx] for i in cheap_idx])
    print("\n-- diversity summary --")
    print(f"  mean pairwise correctness-corr among cheap members: {mean_pair:.3f}")
    print(f"  mean cheap-vs-heavy correctness-corr:                {mean_vs_heavy:.3f}")
    print(f"  BAC spread (cheap): {bac[cheap_idx].min():.1f}% – {bac[cheap_idx].max():.1f}%")
    return names, bac, R


def main(argv=None):
    ap = argparse.ArgumentParser(description="Merge member caches + decorrelation audit.")
    ap.add_argument("--caches", nargs="+", required=True, help="all member .npz caches to merge")
    ap.add_argument("--out", default="stack_all.npz", help="merged aligned cache to write")
    ap.add_argument("--heavy", nargs="+", default=["eegencoder", "fbcnet"],
                    help="member names to treat as the heavy reference in the audit")
    ap.add_argument("--dead-bac", type=float, default=40.0)
    ap.add_argument("--redundant", type=float, default=0.75)
    args = ap.parse_args(argv)

    stores = [S.load_probs(c) for c in args.caches]
    merged = S.merge_stores(stores)               # asserts trial alignment across every cache
    S.save_probs(merged, args.out)
    audit(merged, args.heavy, args.dead_bac, args.redundant)


if __name__ == "__main__":
    main()
