"""
Hard-subject diagnostic: is the cross-subject gap driven by GEOMETRIC OUTLIER subjects?
=======================================================================================
Standalone, additive analysis (no package imports, no GPU). Answers: does a subject's
Riemannian outlierness -- how far its covariance geometry sits from the rest of the group --
predict how badly the model transfers to it?

For each subject:
  * center   = Riemannian (Frechet) geometric mean of that subject's UNIT-TRACE trial
               covariances (its covariance signature; unit-trace removes amplitude so this
               is geometry/structure, not power).
  * outlierness = AIRM distance from that center to the leave-one-out geometric mean of the
               OTHER 8 subjects' centers -- literally "how far is this subject from the
               training population it must transfer from".
Then correlate outlierness with per-fold transfer accuracy (from a LOSO probs cache) and
save a labelled scatter.

WHY IT MATTERS: EA/RA recenter only the MEAN covariance to identity; they cannot fix a
subject whose whole covariance DISTRIBUTION is far out. A strong negative correlation means
the residual gap is outlier-driven -> the productive lever is stronger / outlier-robust
domain adaptation (or honest per-subject-variance reporting), NOT another model or partner
(FBCNet and the RA Riemannian member both failed on exactly these subjects).

Geometric mean: uses pyriemann.utils.mean.mean_covariance(metric='riemann') if importable,
else a self-contained numpy eigh AIRM iteration (identical mean).

RUN (from desktop_handoff, any env with numpy+matplotlib):
    python diagnose_subjects.py --acc-cache ens_loso8_ea_final.npz --member eegencoder \
        --which final --fig subject_outlierness.png
"""
from __future__ import annotations
import argparse
import numpy as np


# --------------------------------------------------------------- SPD helpers (batched, eigh)
def _sym(A):
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def _apply(A, f, floor=None):
    w, V = np.linalg.eigh(_sym(A))
    if floor is not None:
        w = np.clip(w, floor, None)
    return (V * f(w)[..., None, :]) @ np.swapaxes(V, -1, -2)


_invsqrt = lambda A: _apply(A, lambda w: 1.0 / np.sqrt(w), 1e-18)
_sqrtm = lambda A: _apply(A, np.sqrt, 1e-18)
_logm = lambda A: _apply(A, np.log, 1e-18)
_expm = lambda A: _apply(A, np.exp)


def _geomean_numpy(C, it=40, tol=1e-10):
    M = C.mean(0)
    for _ in range(it):
        Msi = _invsqrt(M[None])[0]; Ms = _sqrtm(M[None])[0]
        S = _logm(np.einsum("ij,njk,kl->nil", Msi, C, Msi)).mean(0)
        M = _sym(Ms @ _expm(S[None])[0] @ Ms)
        if np.linalg.norm(S) < tol:
            break
    return M


def _geomean(C):
    try:
        from pyriemann.utils.mean import mean_covariance
        return np.asarray(mean_covariance(C, metric="riemann"), dtype=np.float64)
    except Exception:
        return _geomean_numpy(np.asarray(C, dtype=np.float64))


def _airm(A, B):
    Ai = _invsqrt(A[None])[0]
    w = np.linalg.eigvalsh(_sym(Ai @ B @ Ai))
    w = np.clip(w, 1e-18, None)
    return float(np.sqrt(np.sum(np.log(w) ** 2)))


# --------------------------------------------------------------- data
def _subject_center(s, data_dir, normalize):
    d = np.load(f"{data_dir}/A{s:02d}.npz")
    X = np.concatenate([d["X_train"], d["X_test"]], 0).squeeze(1).astype(np.float64)  # (N,22,T)
    C = np.einsum("nct,ndt->ncd", X, X)                       # per-trial covariance
    if normalize == "trace":
        C = C / np.trace(C, axis1=1, axis2=2)[:, None, None]  # unit trace -> structure
    C = C + 1e-6 * np.eye(C.shape[-1])[None]
    return _geomean(C)


def _bac(y, p):
    y = np.asarray(y); pred = np.asarray(p).argmax(1)
    return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]) * 100


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Riemannian subject-outlierness vs LOSO transfer accuracy.")
    ap.add_argument("--data-dir", default="../data/prepared/data_final")
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--normalize", choices=["trace", "raw"], default="trace")
    ap.add_argument("--acc-cache", default="ens_loso8_ea_final.npz",
                    help="LOSO probs cache with per-fold <sid>|y and <sid>|<member>|<which>")
    ap.add_argument("--member", default="eegencoder")
    ap.add_argument("--which", default="final", choices=["final", "honest", "val"])
    ap.add_argument("--fig", default="subject_outlierness.png")
    args = ap.parse_args()

    centers = {s: _subject_center(s, args.data_dir, args.normalize) for s in args.subjects}
    out = {}
    for s in args.subjects:
        others = np.stack([centers[j] for j in args.subjects if j != s])
        out[s] = _airm(centers[s], _geomean(others))

    z = np.load(args.acc_cache, allow_pickle=True)
    order = [str(x) for x in z["__order__"]]
    acc = {int(f[1:]): _bac(z[f"{f}|y"], z[f"{f}|{args.member}|{args.which}"]) for f in order}

    xs = [out[s] for s in args.subjects]
    ys = [acc[s] for s in args.subjects]
    r = float(np.corrcoef(xs, ys)[0, 1])

    print(f"{'subj':5}{'outlierness':>12}{'transfer%':>11}")
    for s in args.subjects:
        print(f"A{s:02d} {out[s]:12.3f}{acc[s]:11.1f}")
    print(f"\ncorr(outlierness, transfer) = {r:.3f}")
    print("most outlying -> least:", ["A%02d" % s for s in sorted(args.subjects, key=lambda s: -out[s])])

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 5.0), dpi=140)
    ax.scatter(xs, ys, s=70, c="#2b6cb0", zorder=3, edgecolor="white", linewidth=1.2)
    for s in args.subjects:
        ax.annotate(f"A{s:02d}", (out[s], acc[s]), textcoords="offset points",
                    xytext=(7, 4), fontsize=10, color="#1a202c")
    a, b = np.polyfit(xs, ys, 1)
    xl = np.array([min(xs), max(xs)])
    ax.plot(xl, a * xl + b, "--", color="#e53e3e", lw=1.6, zorder=2,
            label=f"fit (r = {r:.2f})")
    ax.set_xlabel("Riemannian outlierness  (AIRM distance to LOO group mean)", fontsize=11)
    ax.set_ylabel(f"LOSO transfer accuracy  (BAC %, {args.member}/{args.which})", fontsize=11)
    ax.set_title("Cross-subject gap is driven by geometric outlier subjects", fontsize=12)
    ax.grid(True, alpha=0.25, zorder=0)
    ax.legend(loc="upper right", fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(args.fig)
    print(f"[saved] {args.fig}")


if __name__ == "__main__":
    main()
