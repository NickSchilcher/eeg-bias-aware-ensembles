"""
Filter-bank loader  ->  dataset key '2a_fb'.  For FBCNet / FBMSNet.

Decomposes the 2a_ee data into N_BANDS contiguous 4 Hz sub-bands spanning 4-40 Hz
(the standard FBCNet filter bank) using zero-phase Butterworth filters, computed
ON THE FLY from the existing data_final npz. Nothing new is written to disk --
the full 4-D filter bank would be ~4.6 GB, and filtering 288x22x1125 nine times
takes well under a second per subject.

KEY DESIGN POINT: the harness engine expects X as (N, C, T). Rather than change
the engine to carry a 4-D tensor, the bands are FOLDED INTO THE CHANNEL AXIS:

    (N, n_bands, 22, T)  ->  (N, n_bands * 22, T)      i.e. (N, 198, 1125)

so `n_chans` reported to the model is 198. FBCNet/FBMSNet reshape back to
(N, n_bands, 22, T) inside their forward pass using cfg["n_bands"]. This keeps
engine.py, resampling, S&R augmentation and the ensemble path all unchanged.

If you change N_BANDS here you MUST change n_bands in the model configs to match.
"""
from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
import scipy.signal as sg

from .datamod_ee import (EE_DATA_DIR, _stratified_holdout, VAL_SEED,
                         N_CLASSES, SUBJECTS)

SFREQ = 250.0
# 9 contiguous 4 Hz bands, 4-40 Hz -- the FBCNet default filter bank.
BANDS = [(lo, lo + 4) for lo in range(4, 40, 4)]
N_BANDS = len(BANDS)          # 9
N_EEG_CHANS = 22
N_CHANS_FB = N_BANDS * N_EEG_CHANS   # 198
FILT_ORDER = 4

# Source data: the original broadband 2a_ee prep (data_final). We filter the
# broadband signal into sub-bands rather than re-filtering already-bandpassed
# data, to avoid cascading filters.
FB_SOURCE_DIR = Path(os.environ.get("FB_SOURCE_DIR", str(EE_DATA_DIR)))


def _sos(lo, hi):
    return sg.butter(FILT_ORDER, [lo / (SFREQ / 2), hi / (SFREQ / 2)],
                     btype="band", output="sos")


_SOS = [_sos(lo, hi) for lo, hi in BANDS]


def _filter_bank(X: np.ndarray) -> np.ndarray:
    """(N, 22, T) -> (N, N_BANDS*22, T), zero-phase per band."""
    out = np.empty((X.shape[0], N_CHANS_FB, X.shape[-1]), dtype=np.float32)
    for i, sos in enumerate(_SOS):
        band = sg.sosfiltfilt(sos, X, axis=-1)
        out[:, i * N_EEG_CHANS:(i + 1) * N_EEG_CHANS, :] = band.astype(np.float32)
    return out


# Cache size is deliberately SMALL. One cached subject is
# (288,198,1125)+(288,198,1125) float32 ~= 0.5 GB, so caching all 9 would hold
# ~4.6 GB of RAM. Re-filtering costs well under a second, so we trade a little
# CPU for a lot of headroom. Raise FB_CACHE only if you have RAM to spare.
_FB_CACHE = int(os.environ.get("FB_CACHE", "2"))


@lru_cache(maxsize=_FB_CACHE)
def _load_fb(subject: int):
    """Load + filter one subject. Cached (small); see _FB_CACHE note above."""
    path = FB_SOURCE_DIR / f"A{subject:02d}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Source file not found: {path}\n"
            f"2a_fb is built from the 2a_ee data; set FB_SOURCE_DIR or EE_DATA_DIR."
        )
    d = np.load(path)
    Xtr = np.ascontiguousarray(d["X_train"]).astype(np.float32).squeeze(1)
    Xte = np.ascontiguousarray(d["X_test"]).astype(np.float32).squeeze(1)
    ytr = d["y_train"].reshape(-1).astype(np.int64)
    yte = d["y_test"].reshape(-1).astype(np.int64)
    return _filter_bank(Xtr), ytr, _filter_bank(Xte), yte


def get_subject_fb(subject: int, use_ea: bool = False, val_frac: float = 0.2, **_ignore):
    """Return the autosearch data dict with filter-bank channels (use_ea ignored)."""
    x_tr, y_tr, x_te, y_te = _load_fb(subject)
    rng = np.random.default_rng(VAL_SEED + subject)
    tr_mask, val_mask = _stratified_holdout(y_tr, val_frac, rng)
    return {
        "Xtr": x_tr[tr_mask], "ytr": y_tr[tr_mask],
        "Xval": x_tr[val_mask], "yval": y_tr[val_mask],
        "Xte": x_te, "yte": y_te,
        "n_chans": N_CHANS_FB, "n_classes": N_CLASSES,
    }


def subject_ids_fb():
    return [(s, f"A{s:02d}") for s in SUBJECTS]
