"""
Loader for the EEGEncoder-style prepared BCIC-IV-2a data ("2a_ee" dataset key).

Reads the per-subject arrays created by prepare_eegencoder.py:
    <EE_DATA_DIR>/A0{s}.npz  ->  X_train (N,1,22,1125), y_train, X_test, y_test

and returns the SAME dict contract the autosearch engine expects:
    {Xtr, ytr, Xval, yval, Xte, yte, n_chans, n_classes}
with X as (N, C=22, T=1125) numpy float32.

Important properties (differs from the standard 2a path on purpose):
  * data is ALREADY per-channel standardized (fit on train) -> do NOT re-scale
  * NO Euclidean Alignment was applied -> run with use_ea=False; this loader
    ignores EA entirely
  * VAL is a stratified hold-out from TRAIN only, fixed seed per subject
    (matches datamod.VAL_SEED convention: 12345 + subject)

Integration: drop this file in autosearch/ and add two small branches to
datamod.py (see the patch in the chat / bottom of this file).
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np

# Where the prepared A0*.npz live. Override with env var EE_DATA_DIR if you
# move them into the repo (e.g. downstream/datasets/downstream/Data/BCIC_2a_ee/).
EE_DATA_DIR = Path(os.environ.get(
    "EE_DATA_DIR",
    str(Path(__file__).resolve().parents[1] / "data" / "prepared" / "data_final"),
))

VAL_SEED = 12345
N_CHANS = 22
N_CLASSES = 4
SUBJECTS = list(range(1, 10))


def _stratified_holdout(y: np.ndarray, val_frac: float, rng: np.random.Generator):
    """Same logic as datamod._stratified_holdout: per-class fractional hold-out."""
    val_idx = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = max(1, int(round(len(idx) * val_frac)))
        val_idx.extend(idx[:k].tolist())
    val_mask = np.zeros(len(y), dtype=bool)
    val_mask[val_idx] = True
    return ~val_mask, val_mask


def _load_npz(subject: int):
    path = EE_DATA_DIR / f"A{subject:02d}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared file not found: {path}\n"
            f"Set EE_DATA_DIR or move the A0*.npz there."
        )
    d = np.load(path)
    # (N,1,22,1125) -> (N,22,1125); engine wants (N, C, T)
    Xtr = np.ascontiguousarray(d["X_train"]).astype(np.float32).squeeze(1)
    Xte = np.ascontiguousarray(d["X_test"]).astype(np.float32).squeeze(1)
    ytr = d["y_train"].reshape(-1).astype(np.int64)
    yte = d["y_test"].reshape(-1).astype(np.int64)
    return Xtr, ytr, Xte, yte


def get_subject_ee(subject: int, use_ea: bool = False, val_frac: float = 0.2, **_ignore):
    """Return the autosearch data dict for one subject. use_ea is ignored (the
    data was built with no EA); extra kwargs (e.g. val_strategy) are ignored."""
    x_tr, y_tr, x_te, y_te = _load_npz(subject)
    rng = np.random.default_rng(VAL_SEED + subject)
    tr_mask, val_mask = _stratified_holdout(y_tr, val_frac, rng)
    return {
        "Xtr": x_tr[tr_mask], "ytr": y_tr[tr_mask],
        "Xval": x_tr[val_mask], "yval": y_tr[val_mask],
        "Xte": x_te, "yte": y_te,
        "n_chans": N_CHANS, "n_classes": N_CLASSES,
    }


def subject_ids_ee():
    return [(s, f"A{s:02d}") for s in SUBJECTS]


# ---------------------------------------------------------------------------
# PATCH for autosearch/datamod.py  (add these two branches at the TOP of the
# respective functions so `--dataset 2a_ee` routes here):
#
#   def get_subject(dataset, subject, use_ea=True, val_frac=0.2, **kw):
#       if dataset == "2a_ee":
#           from .datamod_ee import get_subject_ee
#           return get_subject_ee(subject, use_ea=use_ea, val_frac=val_frac, **kw)
#       ...  # existing body unchanged
#
#   def subject_ids(dataset):
#       if dataset == "2a_ee":
#           from .datamod_ee import subject_ids_ee
#           return subject_ids_ee()
#       ...  # existing body unchanged
# ---------------------------------------------------------------------------
