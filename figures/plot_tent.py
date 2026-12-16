"""
Plot + multi-seed combiner for the TENT / BN-adaptation test-time-adaptation results.
=====================================================================================
Standalone (numpy + matplotlib). Loads one or more ens_tent*.npz caches (one per seed),
prints per-seed and seed-averaged tables, and saves a per-fold bar figure (baseline vs
BN-adapt) with the geometric-outlier folds marked.

Seed-averaging is done on the PROBABILITIES (average each fold's softmax across seeds, then
score) -- the proper way to combine seeds, matching how the pipeline seed-averages elsewhere.

RUN:
    python plot_tent.py ens_tent.npz                      # seed 7 only
    python plot_tent.py ens_tent.npz ens_tent_s11.npz     # 2-seed confirm + seed-avg
    (optional: --fig tent_results.png  --outliers A02 A05 A06)
"""
from __future__ import annotations
import argparse
import numpy as np

def bac(y, p):
    y = np.asarray(y); pred = np.asarray(p).argmax(1)
    return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]) * 100

def load(fn):
    d = np.load(fn, allow_pickle=True)
    folds = [str(x) for x in d["__folds__"]]
    steps = [int(x) for x in d["__steps__"]]
    probs = {}  # sid -> {"y":..., "baseline":arr, step:arr}
    for f in folds:
        e = {"y": d[f"{f}|y"], "baseline": d[f"{f}|baseline"]}
        for s in steps:
            e[s] = d[f"{f}|tent{s}"]
        probs[f] = e
    return folds, steps, probs

def col_labels(steps):
    return ["baseline"] + [("bn-stats" if s == 0 else f"tent@{s}") for s in steps]

def table(folds, steps, probs, outliers, title):
    cols = col_labels(steps)
    print(f"\n[{title}]")
    print(f"{'fold':6}" + "".join(f"{c:>10}" for c in cols))
    accs = {c: [] for c in cols}
    for f in folds:
        y = probs[f]["y"]
        row = [bac(y, probs[f]["baseline"])] + [bac(y, probs[f][s]) for s in steps]
        for c, v in zip(cols, row):
            accs[c].append(v)
        mark = " *" if f in outliers else ""
        print(f"{f:6}" + "".join(f"{v:10.1f}" for v in row) + mark)
    print(f"{'MEAN':6}" + "".join(f"{np.mean(accs[c]):10.1f}" for c in cols))
    oi = [i for i, f in enumerate(folds) if f in outliers]
    if oi:
        print(f"{'OUTL':6}" + "".join(f"{np.mean([accs[c][i] for i in oi]):10.1f}" for c in cols)
              + "   (* = outlier folds)")
    return {c: np.array(accs[c]) for c in cols}

def seed_average(caches):
    """Average softmax probs across caches (seeds) per fold per level."""
    folds, steps, p0 = caches[0]
    avg = {}
    for f in folds:
        e = {"y": p0[f]["y"],
             "baseline": np.mean([c[2][f]["baseline"] for c in caches], axis=0)}
        for s in steps:
            e[s] = np.mean([c[2][f][s] for c in caches], axis=0)
        avg[f] = e
    return folds, steps, avg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caches", nargs="+", help="ens_tent*.npz files (one per seed)")
    ap.add_argument("--outliers", nargs="*", default=["A02", "A05", "A06"])
    ap.add_argument("--fig", default="tent_results.png")
    args = ap.parse_args()

    caches = [load(fn) for fn in args.caches]
    outliers = set(args.outliers)

    # per-seed tables
    per_seed_means = []
    for fn, cache in zip(args.caches, caches):
        accs = table(cache[0], cache[1], cache[2], outliers, f"seed file: {fn}")
        per_seed_means.append(accs)

    # seed-averaged (if >1)
    if len(caches) > 1:
        favg = seed_average(caches)
        accs_plot = table(favg[0], favg[1], favg[2], outliers, "SEED-AVERAGED (probs averaged across seeds)")
        folds, steps = favg[0], favg[1]
        # per-seed delta stability
        print("\n[stability] bn-adapt minus baseline, per seed:")
        for fn, a in zip(args.caches, per_seed_means):
            d = np.mean(a["bn-stats"]) - np.mean(a["baseline"])
            print(f"   {fn}: {d:+.2f}")
    else:
        accs_plot = per_seed_means[0]
        folds, steps = caches[0][0], caches[0][1]

    # ---- figure: per-fold baseline vs BN-adapt (bn-stats), outliers marked ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = accs_plot["baseline"]; bn = accs_plot["bn-stats"]
    x = np.arange(len(folds)); w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=140)
    b1 = ax.bar(x - w/2, base, w, label="baseline (no adaptation)", color="#a0aec0", zorder=3)
    b2 = ax.bar(x + w/2, bn, w, label="+ BN-adapt (test-time, zero-cal)", color="#2b6cb0", zorder=3)
    for i, f in enumerate(folds):
        d = bn[i] - base[i]
        ax.annotate(f"{d:+.1f}", (x[i] + w/2, bn[i]), textcoords="offset points", xytext=(0, 3),
                    ha="center", fontsize=8, color=("#276749" if d >= 0 else "#c53030"))
        if f in outliers:
            ax.annotate("outlier", (x[i], 2), ha="center", fontsize=7.5, color="#744210", zorder=4)
    ax.axhline(np.mean(base), ls=":", color="#a0aec0", lw=1.2, zorder=2)
    ax.axhline(np.mean(bn), ls="--", color="#2b6cb0", lw=1.4, zorder=2,
               label=f"means: {np.mean(base):.1f} → {np.mean(bn):.1f}  (+{np.mean(bn)-np.mean(base):.1f})")
    ax.set_xticks(x); ax.set_xticklabels([f + ("*" if f in outliers else "") for f in folds])
    ax.set_ylabel("LOSO transfer accuracy (BAC %)", fontsize=11)
    ax.set_ylim(0, 100)
    n_seed = len(caches)
    ax.set_title(f"Test-time BatchNorm adaptation on subject-independent EEGEncoder "
                 f"({'seed-avg of %d' % n_seed if n_seed>1 else 'seed 7'})", fontsize=12)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.grid(True, axis="y", alpha=0.25, zorder=0)
    fig.tight_layout(); fig.savefig(args.fig)
    print(f"\n[saved] {args.fig}")

if __name__ == "__main__":
    main()
