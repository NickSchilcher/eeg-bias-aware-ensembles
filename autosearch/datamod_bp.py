"""
Loader for the BANDPASSED EEGEncoder-style 2a data  ->  dataset key '2a_ee_bp'.

Same contract as datamod_ee, but reads the 4-40 Hz bandpassed npz produced by
eegencoder_prep/prepare_bandpass.py. Everything else (1125 samples, per-channel
train-fit standardization, no EA, seeded stratified 20% val from train) is
identical to '2a_ee', so 2a_ee vs 2a_ee_bp is a clean A/B on the bandpass alone.

Returns X as (N, C=22, T=1125) float32.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np

from .datamod_ee import _stratified_holdout, VAL_SEED, N_CHANS, N_CLASSES, SUBJECTS

BP_DATA_DIR = Path(os.environ.get(
    "BP_DATA_DIR",
    str(Path(__file__).resolve().parents[1] / "data" / "prepared" / "data_bp"),
))


def _load_npz(subject: int):
    path = BP_DATA_DIR / f"A{subject:02d}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Bandpassed file not found: {path}\n"
            f"Run eegencoder_prep/prepare_bandpass.py, or set BP_DATA_DIR."
        )
    d = np.load(path)
    Xtr = np.ascontiguousarray(d["X_train"]).astype(np.float32).squeeze(1)
    Xte = np.ascontiguousarray(d["X_test"]).astype(np.float32).squeeze(1)
    ytr = d["y_train"].reshape(-1).astype(np.int64)
    yte = d["y_test"].reshape(-1).astype(np.int64)
    return Xtr, ytr, Xte, yte


def get_subject_bp(subject: int, use_ea: bool = False, val_frac: float = 0.2, **_ignore):
    """Return the autosearch data dict for one subject (use_ea ignored: no EA in this prep)."""
    x_tr, y_tr, x_te, y_te = _load_npz(subject)
    rng = np.random.default_rng(VAL_SEED + subject)
    tr_mask, val_mask = _stratified_holdout(y_tr, val_frac, rng)
    return {
        "Xtr": x_tr[tr_mask], "ytr": y_tr[tr_mask],
        "Xval": x_tr[val_mask], "yval": y_tr[val_mask],
        "Xte": x_te, "yte": y_te,
        "n_chans": N_CHANS, "n_classes": N_CLASSES,
    }


def subject_ids_bp():
    return [(s, f"A{s:02d}") for s in SUBJECTS]
