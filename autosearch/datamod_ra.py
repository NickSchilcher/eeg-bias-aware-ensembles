"""
Riemannian Alignment (RA) provider  ->  the RA counterpart of EA for the LOSO pool.
====================================================================================
A NEW, ADDITIVE experiment. It DOES NOT modify datamod.py, datamod_loso.py, the cheap
runner, or any cache. It only reuses their code and, at import, registers two new
in-memory LOSO dataset keys (nothing on disk changes).

WHY
---
EA (Euclidean Alignment) is the single biggest lever in the LOSO arm (+6 pts). EA recenters
each subject's trial covariances so their ARITHMETIC mean is identity. RA recenters so their
RIEMANNIAN geometric (Frechet) mean is identity -- the natural mean on the SPD manifold, more
robust to outlier covariances, and it typically beats EA on 2a cross-subject. RA is the same
recipe as EA with ONE change: the reference matrix M is the geometric mean, not the arithmetic
mean; each trial is then whitened x -> M^{-1/2} x (identical to EA's whitening step).

This is a val-FREE alignment swap: judge it on plain-average and per-member per-fold deltas
(no selection involved), on the cheap classical pool first (CPU-fast). If RA beats EA on
ts_lr / fgmdm -- especially on the worst-transferring folds (A02, A05, A06), which is where a
geometric mean should help most -- it is worth taking to the GPU EEGEncoder run.

DATASET KEYS registered (mirror datamod_loso's 1-val protocol, alignment = RA):
    2a_ee_loso_ra   EEGEncoder broadband representation, RA        <- cheap-pool run
    2a_fb_loso_ra   FBCNet 9x4Hz filter-bank representation, RA
  Same 7-train / 1-val / 1-test split as 2a_ee_loso_ea, so RA is a HEAD-TO-HEAD drop-in
  against the EA baseline (cheap pool EA: plain 46.1 / honest-LR 47.2; no-EA 40.0 / 40.9).
  RA is applied to the broadband signal BEFORE the filter bank, exactly as EA is.

RUN (from desktop_handoff, env eegpt311) -- the RA-vs-EA cheap-pool table, 3 alignments:
    :: RA  (this file registers the key, then delegates to the cheap runner)
    python -m autosearch.datamod_ra --members mdm ts_lr fgmdm csp_lda car_bp_lda \
        --dataset 2a_ee_loso_ra --save-probs loso_ee_ra.npz
    :: EA  (existing key, existing runner -- the baseline to beat)
    python -m autosearch.cheap_models.runner --members mdm ts_lr fgmdm csp_lda car_bp_lda \
        --dataset 2a_ee_loso_ea --save-probs loso_ee_ea.npz
    :: none (existing key)
    python -m autosearch.cheap_models.runner --members mdm ts_lr fgmdm csp_lda car_bp_lda \
        --dataset 2a_ee_loso    --save-probs loso_ee_noea.npz
  Then honest-stack each with stack_honest / ensemble_honest --load-probs, and compare
  plain-avg + per-member + per-fold. (Do NOT pass --use-ea to the RA run: the _ra key already
  implies RA; --use-ea is ignored on loso keys anyway.)

NOTE ON THE GEOMETRIC MEAN: uses pyriemann.utils.mean.mean_covariance(metric='riemann') when
available (already a project dep for fbriemann/acm_ts); otherwise a self-contained numpy AIRM
Frechet-mean iteration (eigh-based, SPD-safe). Both compute the same affine-invariant mean.
"""
from __future__ import annotations
import numpy as np

from . import datamod_loso as _dl
from .datamod_ee import _load_npz, N_CHANS, N_CLASSES, SUBJECTS
from .datamod_fb import _filter_bank, N_CHANS_FB
from .datamod_loso import _val_subject


# --------------------------------------------------------------------------- SPD helpers
def _sym(A):
    return 0.5 * (A + A.T)


def _eig_apply(A, f, floor=None):
    """Apply scalar function f to the eigenvalues of a symmetric matrix A."""
    w, V = np.linalg.eigh(_sym(A))
    if floor is not None:
        w = np.clip(w, floor, None)
    return (V * f(w)) @ V.T


def _invsqrtm(A):
    return _eig_apply(A, lambda w: 1.0 / np.sqrt(w), floor=1e-12)


def _sqrtm(A):
    return _eig_apply(A, np.sqrt, floor=1e-12)


def _logm(A):
    return _eig_apply(A, np.log, floor=1e-12)          # SPD -> real log


def _expm_sym(A):
    return _eig_apply(A, np.exp)                        # symmetric tangent -> exp (no floor)


def _geometric_mean_numpy(covs, tol=1e-9, maxiter=60):
    """AIRM Frechet mean of a stack of SPD matrices, eigh-based (no scipy/pyriemann)."""
    M = covs.mean(0)                                   # init at the arithmetic (EA) mean
    for _ in range(maxiter):
        Msi = _invsqrtm(M); Ms = _sqrtm(M)
        S = np.mean([_logm(Msi @ C @ Msi) for C in covs], axis=0)   # mean tangent vector
        M = _sym(Ms @ _expm_sym(S) @ Ms)
        if np.linalg.norm(S) < tol:
            break
    return M


def _geometric_mean(covs):
    try:
        from pyriemann.utils.mean import mean_covariance
        return np.asarray(mean_covariance(covs, metric="riemann"), dtype=np.float64)
    except Exception:
        return _geometric_mean_numpy(covs.astype(np.float64))


def _ra(x: np.ndarray) -> np.ndarray:
    """Riemannian Alignment: whiten by the inverse sqrt of the GEOMETRIC mean covariance.

    Mirrors datamod._ea exactly except the reference matrix M is the Riemannian (Frechet)
    mean of the per-trial covariances instead of their arithmetic mean. Affine-equivariance
    of the geometric mean guarantees the whitened trials' geometric mean covariance is I.
    """
    x = np.asarray(x, dtype=np.float64)
    covs = np.matmul(x, np.transpose(x, (0, 2, 1)))    # (N,C,C) per-trial covariance, raw (as EA)
    tr = np.mean([np.trace(C) for C in covs])
    covs = covs + (1e-6 * tr) * np.eye(covs.shape[-1])[None]   # tiny ridge for PD safety
    M = _geometric_mean(covs)
    W = _invsqrtm(M)                                   # M^{-1/2}
    return np.real(np.einsum("ncs,rc->nrs", x, W)).astype(np.float32)


# --------------------------------------------------------------------------- RA prep + split
def _prep_ra(X: np.ndarray, rep: str) -> np.ndarray:
    X = _ra(np.asarray(X, dtype=np.float32))           # align on this subject's own trials
    if rep == "fb":
        X = _filter_bank(X)                            # (N,22,T) -> (N,198,T), AFTER alignment
    return X


def _subject_all_ra(subject: int, rep: str):
    Xtr, ytr, Xte, yte = _load_npz(subject)
    X = np.concatenate([Xtr, Xte], axis=0)
    y = np.concatenate([ytr, yte], axis=0)
    return _prep_ra(X, rep), y


def _subject_testE_ra(subject: int, rep: str):
    _Xtr, _ytr, Xte, yte = _load_npz(subject)
    return _prep_ra(Xte, rep), yte


def get_subject_loso_ra(rep: str, fold: int, **_ignore):
    """RA-aligned subject-independent split (same 7/1/1 protocol as datamod_loso.get_subject_loso)."""
    val_s = _val_subject(fold)
    train_s = [s for s in SUBJECTS if s not in (fold, val_s)]

    Xs, ys = [], []
    for s in train_s:
        X, y = _subject_all_ra(s, rep)
        Xs.append(X); ys.append(y)
    Xtr = np.concatenate(Xs, axis=0); ytr = np.concatenate(ys, axis=0)

    Xval, yval = _subject_all_ra(val_s, rep)
    Xte, yte = _subject_testE_ra(fold, rep)

    n_chans = N_CHANS_FB if rep == "fb" else N_CHANS
    return {
        "Xtr": Xtr, "ytr": ytr,
        "Xval": Xval, "yval": yval,
        "Xte": Xte, "yte": yte,
        "n_chans": n_chans, "n_classes": N_CLASSES,
        "_loso_ra": {"test": fold, "val": val_s, "train": train_s},
    }


# --------------------------------------------------------------------------- register keys
_RA_KEYS = {"2a_ee_loso_ra": "ee", "2a_fb_loso_ra": "fb"}

_orig_is_loso = _dl.is_loso
_orig_loso_spec = _dl.loso_spec
_orig_get_subject_loso = _dl.get_subject_loso


def _is_loso(dataset: str) -> bool:
    return dataset in _RA_KEYS or _orig_is_loso(dataset)


def _loso_spec(dataset: str):
    if dataset in _RA_KEYS:
        return (_RA_KEYS[dataset] + "ra", False)       # encode RA mode in the rep hand-off
    return _orig_loso_spec(dataset)


def _get_subject_loso(rep: str, fold: int, use_ea: bool = False, **kw):
    if rep in ("eera", "fbra"):
        return get_subject_loso_ra(rep[:2], fold, **kw)
    return _orig_get_subject_loso(rep, fold, use_ea=use_ea, **kw)


def register():
    _dl.is_loso = _is_loso
    _dl.loso_spec = _loso_spec
    _dl.get_subject_loso = _get_subject_loso


register()


# --------------------------------------------------------------------------- thin runner
def main():
    """Register the RA keys, then delegate to the cheap-model runner. Defaults --dataset to
    the RA key if you don't pass one, so the RA cheap-pool run is a one-liner."""
    import sys
    from .cheap_models import runner as cheap_runner
    argv = sys.argv[1:]
    if not any(a == "--dataset" or a.startswith("--dataset=") for a in argv):
        argv = ["--dataset", "2a_ee_loso_ra"] + argv
    cheap_runner.main(argv)


if __name__ == "__main__":
    main()
