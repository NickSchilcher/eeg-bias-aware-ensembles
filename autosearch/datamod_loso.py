"""
LOSO (leave-one-subject-out) provider  ->  SUBJECT-INDEPENDENT protocol.

Train on the OTHER subjects, test on the held-out subject. Zero-calibration: the
held-out (test) subject contributes NO labeled trials to training or selection.

For a held-out test subject s* (the "fold"):
  * TRAIN = the 7 remaining subjects' trials, BOTH sessions T+E, pooled.
  * VAL   = ONE inner held-out subject (the cyclically-next one, != s*), both sessions.
            This is the honest selection signal for epoch / weight / stacker — it is a
            DIFFERENT subject from the test subject, so selection reflects cross-subject
            generalization and never touches s*.
  * TEST  = s*'s session E only (288 trials), scored once. Matches the within-subject
            test definition so the subject-independent number is comparable head-to-head.

So per fold the split is 7 train subjects / 1 val subject / 1 test subject, mirroring the
within-subject 232-train / 56-val / session-E-test ratio one level up (subjects, not trials).

Euclidean Alignment (optional)
------------------------------
EA recenters EACH subject's covariances to identity on that subject's OWN trials, then the
aligned trials are pooled. For the TEST subject EA uses only its UNLABELED trials
(transductive) — no labels are touched, so it stays zero-calibration. Reusing datamod._ea
(the same alignment the within-subject 2a/2b path uses). For the filter-bank representation,
EA is applied to the broadband 22-channel signal BEFORE the bank is built (align once on the
raw signal, then decompose), not on the 198 folded channels.

Dataset keys (routed from datamod.get_subject / datamod.subject_ids):
    2a_ee_loso      EEGEncoder broadband representation, no EA
    2a_ee_loso_ea   EEGEncoder broadband representation, EA
    2a_fb_loso      FBCNet 9x4Hz filter-bank representation, no EA
    2a_fb_loso_ea   FBCNet filter-bank representation, EA
The `subject` argument to get_subject_loso is the FOLD = held-out test subject (1..9).

Everything downstream (runner.py, ensemble_honest.py, stack_honest.py) is unchanged: this
just returns the same {Xtr,ytr,Xval,yval,Xte,yte,n_chans,n_classes} contract for a new key.
"""
from __future__ import annotations
import numpy as np

from .datamod_ee import _load_npz, N_CHANS, N_CLASSES, SUBJECTS
from .datamod_fb import _filter_bank, N_CHANS_FB
from .datamod import _ea


def _val_subject(fold: int) -> int:
    """Deterministic inner-val subject: the cyclically-next subject, guaranteed != fold."""
    return fold + 1 if fold < max(SUBJECTS) else min(SUBJECTS)


def _prep(X: np.ndarray, rep: str, use_ea: bool) -> np.ndarray:
    """Apply EA (per this array's own stats) then, for 'fb', build the filter bank."""
    X = np.asarray(X, dtype=np.float32)
    if use_ea:
        X = _ea(X).astype(np.float32)          # align on this subject's own trials
    if rep == "fb":
        X = _filter_bank(X)                    # (N,22,T) -> (N,198,T), AFTER alignment
    return X


def _subject_all(subject: int, rep: str, use_ea: bool):
    """All trials (session T + E) for one subject, aligned + represented."""
    Xtr, ytr, Xte, yte = _load_npz(subject)    # broadband (N,22,T), both sessions
    X = np.concatenate([Xtr, Xte], axis=0)
    y = np.concatenate([ytr, yte], axis=0)
    return _prep(X, rep, use_ea), y


def _subject_testE(subject: int, rep: str, use_ea: bool):
    """Session E only for the held-out test subject (matches within-subject test)."""
    _Xtr, _ytr, Xte, yte = _load_npz(subject)
    return _prep(Xte, rep, use_ea), yte


def get_subject_loso(rep: str, fold: int, use_ea: bool = False, **_ignore):
    """Subject-independent split for held-out test subject `fold`. rep in {'ee','fb'}."""
    if rep not in ("ee", "fb"):
        raise ValueError(f"rep must be 'ee' or 'fb', got {rep!r}")
    val_s = _val_subject(fold)
    train_s = [s for s in SUBJECTS if s not in (fold, val_s)]

    Xs, ys = [], []
    for s in train_s:
        X, y = _subject_all(s, rep, use_ea)
        Xs.append(X); ys.append(y)
    Xtr = np.concatenate(Xs, axis=0)
    ytr = np.concatenate(ys, axis=0)

    Xval, yval = _subject_all(val_s, rep, use_ea)     # inner-val subject (T+E)
    Xte, yte = _subject_testE(fold, rep, use_ea)      # test subject, session E

    n_chans = N_CHANS_FB if rep == "fb" else N_CHANS
    return {
        "Xtr": Xtr, "ytr": ytr,
        "Xval": Xval, "yval": yval,
        "Xte": Xte, "yte": yte,
        "n_chans": n_chans, "n_classes": N_CLASSES,
        "_loso": {"test": fold, "val": val_s, "train": train_s},
    }


def subject_ids_loso():
    """One entry per fold; sid = the held-out TEST subject, so per-fold BAC reads per-subject."""
    return [(s, f"A{s:02d}") for s in SUBJECTS]


# dataset-key helpers used by the datamod.py routing patch
_LOSO_KEYS = {
    "2a_ee_loso":    ("ee", False),
    "2a_ee_loso_ea": ("ee", True),
    "2a_fb_loso":    ("fb", False),
    "2a_fb_loso_ea": ("fb", True),
}


def is_loso(dataset: str) -> bool:
    return dataset in _LOSO_KEYS


def loso_spec(dataset: str):
    """(rep, use_ea) for a loso dataset key."""
    return _LOSO_KEYS[dataset]
