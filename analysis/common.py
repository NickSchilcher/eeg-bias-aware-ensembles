"""Shared helpers for the numpy-only analysis (no torch, no sklearn).

Every number in the paper's results tables is computed from saved per-trial class probabilities
(`.npz` caches). By default they are read from `caches/`; set CACHE_DIR to read your own re-run
outputs instead (e.g. CACHE_DIR=outputs).
"""
import os
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.environ.get("CACHE_DIR", os.path.join(_REPO, "caches"))
SUBJECTS = [f"A0{i}" for i in range(1, 10)]
_loaded = {}


def load(name):
    """Load a cache once (keys look like 'A01|y', 'A01|eegencoder|final', 'A01|shot|5', ...)."""
    if name not in _loaded:
        _loaded[name] = np.load(os.path.join(CACHE_DIR, name), allow_pickle=True)
    return _loaded[name]


def bac(y, p):
    """Balanced accuracy in %, labels first. p: (n, K) probabilities or (n,) predicted labels."""
    pr = p.argmax(1) if p.ndim == 2 else p
    return float(np.mean([(pr[y == c] == c).mean() for c in np.unique(y)])) * 100


def lofo(bc):
    """Leave-one-fold-out selection (paper Eq. 4).

    bc: {setting: [per-fold BAC for the 9 folds]}. Fold i takes the setting with the best mean over
    the other 8 folds; returns (mean of the per-fold picks, picks, chosen settings).
    """
    picks, chosen = [], []
    for i in range(len(SUBJECTS)):
        best = max(bc, key=lambda k: np.mean([bc[k][j] for j in range(len(SUBJECTS)) if j != i]))
        picks.append(bc[best][i]); chosen.append(best)
    return float(np.mean(picks)), picks, chosen


def paired_se(a, b):
    """Mean and standard error of the paired per-subject difference a - b."""
    d = np.asarray(a) - np.asarray(b)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
