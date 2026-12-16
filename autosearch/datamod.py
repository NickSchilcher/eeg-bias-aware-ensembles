"""
Data module for the autosearch harness.

ONE place that loads BCIC 2a / 2b, applies Euclidean Alignment (same as the
repo scripts), and produces a TRAIN / VAL / TEST split. The val split is the
critical bit: model/hyperparameter selection must happen on validation, never
on test, otherwise an automated search just overfits the test set.

Protocols
---------
2a  : within-subject.  train = session T (288),  test = session E (288).
2b  : official split.  train = sessions 1-3 (~400),  test = sessions 4-5 (320).

Validation
----------
There is no separate session-3 file in the preprocessed folders (sessions 1-3
are already concatenated), so VAL is a fixed stratified hold-out from TRAIN
(default 20%). The split uses a FIXED rng seed so every trial/seed sees the
same val set and results are comparable. If you later re-export 2b with
session 3 kept separate, switch `val_strategy='session3'` for a cleaner split.

Returns numpy float32 arrays (N, C, T) at the native 1001 samples. Torch models
resample to their required length in the engine; the Riemann path keeps 1001.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import scipy.io as sio
import scipy.linalg

# data paths are relative to downstream/ (run scripts from there)
PATHS = {
    "2a": Path("../datasets/downstream/Data/BCIC_2a_0_38HZ"),
    "2b": Path("../datasets/downstream/Data/BCIC_2b_0_38HZ"),                 # official 1-3 / 4-5
    "2b_1sess": Path("../datasets/downstream/Data/BCIC_2b_0_38HZ_TrainOn1Session_TestOn2"),
}
META = {
    "2a":      dict(n_chans=22, n_classes=4, subjects=list(range(1, 10)), sid="A"),
    "2b":      dict(n_chans=3,  n_classes=2, subjects=list(range(1, 10)), sid="B"),
    "2b_1sess":dict(n_chans=3,  n_classes=2, subjects=list(range(1, 10)), sid="B"),
    "2a_ee":   dict(n_chans=22, n_classes=4, subjects=list(range(1, 10)), sid="A"),
    # 4-40 Hz bandpassed variant of 2a_ee (A/B on the bandpass alone)
    "2a_ee_bp":dict(n_chans=22, n_classes=4, subjects=list(range(1, 10)), sid="A"),
    # filter bank: 9 x 4 Hz bands folded into the channel axis -> 9*22 = 198
    "2a_fb":   dict(n_chans=198, n_classes=4, subjects=list(range(1, 10)), sid="A"),
}
VAL_SEED = 12345


def _ea(x: np.ndarray) -> np.ndarray:
    R = np.mean(np.matmul(x, np.transpose(x, (0, 2, 1))), axis=0)
    return np.real(np.einsum("ncs,rc->nrs", x, scipy.linalg.fractional_matrix_power(R, -0.5)))


def _load_raw(dataset: str, subject: int, split: str):
    path = PATHS[dataset] / f"sub{subject}_{split}" / "Data.mat"
    mat = sio.loadmat(path)
    x = mat["x_data"].astype(np.float32)
    y = mat["y_data"].reshape(-1).astype(np.int64)
    return x, y


# BCIC-2b official train = sessions 1/2/3 concatenated in order (120/120/160 trials).
# Verified on disk: the 1-session export equals the first 120 train trials, so the
# last 160 are session 3 -> a clean cross-session validation block.
SESSION3_NVAL = 160


def _stratified_holdout(y: np.ndarray, val_frac: float, rng: np.random.Generator):
    val_idx = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = max(1, int(round(len(idx) * val_frac)))
        val_idx.extend(idx[:k].tolist())
    val_mask = np.zeros(len(y), dtype=bool)
    val_mask[val_idx] = True
    return ~val_mask, val_mask


def get_subject(dataset: str, subject: int, use_ea: bool = True, val_frac: float = 0.2,
                val_strategy: str | None = None):
    """Returns dict with Xtr/ytr (train minus val), Xval/yval, Xte/yte.

    val_strategy:
      'session3' (default for 2b) — hold out the last 160 train trials (session 3),
        train on sessions 1-2. EA is fit per block (train / val / test each on their
        own stats), matching how the test file is aligned, so val simulates the real
        session 4->5 generalization instead of an inflated random holdout.
      'holdout'  (default elsewhere) — fixed seeded stratified 20% holdout from train.
    """
    # Subject-independent LOSO keys (2a_ee_loso[_ea] / 2a_fb_loso[_ea]) -> route out.
    from .datamod_loso import is_loso, loso_spec, get_subject_loso
    if is_loso(dataset):
        rep, ea = loso_spec(dataset)
        return get_subject_loso(rep, subject, use_ea=ea)
    # EEGEncoder-style prepared 2a: already standardized, no EA -> route out.
    if dataset == "2a_ee":
        from .datamod_ee import get_subject_ee
        return get_subject_ee(subject, use_ea=use_ea, val_frac=val_frac)
    if dataset == "2a_ee_bp":
        from .datamod_bp import get_subject_bp
        return get_subject_bp(subject, use_ea=use_ea, val_frac=val_frac)
    if dataset == "2a_fb":
        from .datamod_fb import get_subject_fb
        return get_subject_fb(subject, use_ea=use_ea, val_frac=val_frac)

    if val_strategy is None:
        val_strategy = "session3" if dataset == "2b" else "holdout"

    x_tr, y_tr = _load_raw(dataset, subject, "train")
    x_te, y_te = _load_raw(dataset, subject, "test")

    def ea(a):
        return _ea(a).astype(np.float32) if use_ea else a.astype(np.float32)

    if val_strategy == "session3" and x_tr.shape[0] > SESSION3_NVAL:
        n = SESSION3_NVAL
        Xtr, ytr = ea(x_tr[:-n]), y_tr[:-n]          # sessions 1-2
        Xval, yval = ea(x_tr[-n:]), y_tr[-n:]        # session 3, aligned on its own stats
    else:
        x_tr = ea(x_tr)
        rng = np.random.default_rng(VAL_SEED + subject)
        tr_mask, val_mask = _stratified_holdout(y_tr, val_frac, rng)
        Xtr, ytr = x_tr[tr_mask], y_tr[tr_mask]
        Xval, yval = x_tr[val_mask], y_tr[val_mask]

    return {
        "Xtr": Xtr, "ytr": ytr,
        "Xval": Xval, "yval": yval,
        "Xte": ea(x_te), "yte": y_te,
        "n_chans": META[dataset]["n_chans"], "n_classes": META[dataset]["n_classes"],
    }


def subject_ids(dataset: str):
    from .datamod_loso import is_loso, subject_ids_loso
    if is_loso(dataset):
        return subject_ids_loso()
    if dataset == "2a_ee":
        from .datamod_ee import subject_ids_ee
        return subject_ids_ee()
    if dataset == "2a_ee_bp":
        from .datamod_bp import subject_ids_bp
        return subject_ids_bp()
    if dataset == "2a_fb":
        from .datamod_fb import subject_ids_fb
        return subject_ids_fb()
    m = META[dataset]
    return [(s, f"{m['sid']}0{s}") for s in m["subjects"]]
