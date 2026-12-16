"""
LOSO-8  ->  SUBJECT-INDEPENDENT, ALL-8-SUBJECT TRAIN, FINAL-EPOCH report.
============================================================================
A NEW, ADDITIVE experiment. It DOES NOT touch datamod.py, datamod_loso.py,
ensemble_honest.py, or any existing cache. It only *reuses* their code and,
at import time, registers four new in-memory dataset keys by wrapping the
datamod_loso routing hooks (no file on disk is modified).

WHY THIS EXPERIMENT
-------------------
The single-inner-val LOSO protocol (datamod_loso.py: 7 train / 1 val / 1 test)
selects the epoch on ONE held-out subject whose accuracy is anti-correlated with
the test subject (r ~= -0.58 in ens_loso_ea_fast.npz). Result: honest (best-val-
epoch) 66.6 < final-epoch 68.4 -- selection HURTS.

This variant does the two clean things that follow from that:
  1. TRAIN ON ALL 8 non-test subjects (reclaim the subject that was spent as the
     inner-val subject -> more subjects = better subject-independent transfer).
  2. Report the FINAL epoch (no cross-subject val selection at all).

It is EEGEncoder-only on purpose: cross-subject, FBCNet collapses (~47%) and the
fixed-weight EEGEncoder+FBCNet ensemble (67.3) scores BELOW EEGEncoder alone
(68.4); with no held-out subject there is also no honest signal to down-weight
FBCNet. A deep+Riemannian ensemble is a separate, later experiment.

SPLIT (per held-out test subject s*, the "fold")
------------------------------------------------
  TRAIN = the OTHER 8 subjects, both sessions T+E, pooled (~4,608 trials),
          MINUS a small in-distribution stratified holdout (LOSO8_VAL_FRAC).
  VAL   = that in-distribution holdout (SAME subjects as train, different trials).
          It is NOT a cross-subject signal, so it does not suffer the -0.58
          anti-correlation. It never contains the test subject -> still honest.
  TEST  = s*'s session E only (288), scored once. Same test definition as the
          within-subject and the original LOSO runs, so numbers are comparable.

TWO NUMBERS COME OUT OF ONE RUN
-------------------------------
  final  = last-epoch test BAC, trained on the pooled 8 subjects. *** HEADLINE ***
           This is exactly "train on all 8, pick the final epoch".
  honest = a BONUS fully-honest number: best-epoch chosen on the IN-DISTRIBUTION
           val (early stopping on same-subject trials). Answers "does in-distribution
           early stopping beat blind final-epoch?" -- a legitimate honest selector,
           unlike the broken single-inner-subject one. Valid because VAL and TRAIN
           are disjoint trials.
  (The cross-subject-val 'honest' column of ens_loso_ea_fast.npz has no analogue
   here by design -- that broken selector is the thing we are removing.)

DATASET KEYS registered (mirror the datamod_loso naming, with an '8'):
    2a_ee_loso8      EEGEncoder broadband, all-8 train, no EA
    2a_ee_loso8_ea   EEGEncoder broadband, all-8 train, EA          <- the run to do
    2a_fb_loso8      FBCNet filter-bank,  all-8 train, no EA        (provided for symmetry)
    2a_fb_loso8_ea   FBCNet filter-bank,  all-8 train, EA

RUN (from desktop_handoff, env eegpt311; mirrors the ens_loso_ea_fast fast config):
    python -m autosearch.loso8_eegencoder --ea --epochs 120 --batch-size 128 \
        --aug-mult 1 --seeds 7 --save-probs ens_loso8_ea_final.npz
    :: resumable/checkpointed per fold (same machinery as ensemble_honest);
    :: re-print numbers from a finished cache with no GPU:
    python -m autosearch.loso8_eegencoder --load-probs ens_loso8_ea_final.npz
"""
from __future__ import annotations
import argparse
import numpy as np

from . import datamod
from . import datamod_loso as _dl
from . import ensemble_honest as _eh
from .datamod_loso import _subject_all, _subject_testE, SUBJECTS

# In-distribution val holdout fraction carved from the pooled 8-subject training set.
# Small: it only exists to (a) satisfy the runner contract and (b) provide the BONUS
# honest early-stopping column. The headline 'final' number ignores it.
LOSO8_VAL_FRAC = 0.10

# The four new keys -> (base representation, use_ea). Base rep is 'ee'/'fb' exactly as
# datamod_loso uses it; the "all-8" behaviour is handled by _get_subject_loso8 below.
_LOSO8_KEYS = {
    "2a_ee_loso8":    ("ee", False),
    "2a_ee_loso8_ea": ("ee", True),
    "2a_fb_loso8":    ("fb", False),
    "2a_fb_loso8_ea": ("fb", True),
}


def _get_subject_loso8(rep: str, fold: int, use_ea: bool = False, **_ignore):
    """All-8-subject-train subject-independent split for held-out test subject `fold`."""
    train_s = [s for s in SUBJECTS if s != fold]        # ALL 8 others (nothing spent on val)

    Xs, ys = [], []
    for s in train_s:
        X, y = _subject_all(s, rep, use_ea)             # both sessions, EA + representation
        Xs.append(X); ys.append(y)
    Xtr = np.concatenate(Xs, axis=0)
    ytr = np.concatenate(ys, axis=0)

    # In-distribution stratified holdout (disjoint from train), deterministic per fold.
    rng = np.random.default_rng(datamod.VAL_SEED + fold)
    tr_mask, val_mask = datamod._stratified_holdout(ytr, LOSO8_VAL_FRAC, rng)
    Xval, yval = Xtr[val_mask], ytr[val_mask]
    Xtr, ytr = Xtr[tr_mask], ytr[tr_mask]

    Xte, yte = _subject_testE(fold, rep, use_ea)        # test subject, session E, scored once

    from .datamod_ee import N_CHANS, N_CLASSES
    from .datamod_fb import N_CHANS_FB
    n_chans = N_CHANS_FB if rep == "fb" else N_CHANS
    return {
        "Xtr": Xtr, "ytr": ytr,
        "Xval": Xval, "yval": yval,
        "Xte": Xte, "yte": yte,
        "n_chans": n_chans, "n_classes": N_CLASSES,
        "_loso8": {"test": fold, "train": train_s, "val_frac": LOSO8_VAL_FRAC},
    }


# ---------------------------------------------------------------------------
# Register the new keys by wrapping datamod_loso's routing hooks IN MEMORY.
# datamod.get_subject / datamod.subject_ids re-import these names from datamod_loso
# on every call, so replacing the module attributes here is enough -- no edit to any
# file, and every existing key keeps its exact original behaviour (delegated below).
# ---------------------------------------------------------------------------
_orig_is_loso = _dl.is_loso
_orig_loso_spec = _dl.loso_spec
_orig_get_subject_loso = _dl.get_subject_loso


def _is_loso(dataset: str) -> bool:
    return dataset in _LOSO8_KEYS or _orig_is_loso(dataset)


def _loso_spec(dataset: str):
    # Encode "all-8" mode in the rep string ('ee8'/'fb8') so it survives the single
    # (rep, use_ea) hand-off that datamod.get_subject makes to get_subject_loso.
    if dataset in _LOSO8_KEYS:
        rep, ea = _LOSO8_KEYS[dataset]
        return (rep + "8", ea)
    return _orig_loso_spec(dataset)


def _get_subject_loso(rep: str, fold: int, use_ea: bool = False, **kw):
    if rep in ("ee8", "fb8"):
        return _get_subject_loso8(rep[:2], fold, use_ea=use_ea, **kw)
    return _orig_get_subject_loso(rep, fold, use_ea=use_ea, **kw)


def register():
    """Idempotently install the loso8 routing into datamod_loso (in memory)."""
    _dl.is_loso = _is_loso
    _dl.loso_spec = _loso_spec
    _dl.get_subject_loso = _get_subject_loso
    # subject_ids_loso is dataset-agnostic (returns all 9 folds) -> reused unchanged.


register()   # active as soon as this module is imported


# ---------------------------------------------------------------------------
# Driver: reuse ensemble_honest.train_all / combine / save_probs / load_probs.
# Single EEGEncoder member; config is the WITHIN-SUBJECT peek_aug config that LOSO
# already reuses (loaded via the base "2a_ee" name so _load_cfg's normaliser is a
# no-op and reads the correct study).
# ---------------------------------------------------------------------------
def _report(store):
    combo = _eh.combine(store, [1.0])
    final = combo["mean_final"] * 100.0
    honest = combo["mean_honest"] * 100.0
    print("\n================ LOSO-8 (all-8 train) EEGEncoder ================")
    print(f"  folds completed: {len(store['order'])}  ({', '.join(store['order'])})")
    print(f"  *** final-epoch (train on all 8, no selection) = {final:.2f}%  <- HEADLINE")
    print(f"      in-distribution early-stop (bonus honest)  = {honest:.2f}%")
    print("  per-subject final:",
          " ".join(f"{k}:{v['final']*100:.1f}" for k, v in combo["per_subject"].items()))
    print("  per-subject e-stop:",
          " ".join(f"{k}:{v['honest']*100:.1f}" for k, v in combo["per_subject"].items()))
    print(f"  (reference: original 7-train fast config -> final 68.4 / honest 66.6)")
    return combo


def main():
    ap = argparse.ArgumentParser(
        description="Subject-independent EEGEncoder, trained on ALL 8 non-test subjects, "
                    "final-epoch report (no cross-subject val selection).")
    ap.add_argument("--ea", action="store_true", help="use Euclidean Alignment (2a_ee_loso8_ea)")
    ap.add_argument("--trial", type=int, default=40, help="EEGEncoder peek_aug trial # (default 40)")
    ap.add_argument("--study", default="peek_aug", help="config study (default peek_aug)")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--aug-mult", type=float, default=1.0, help="S&R aug amount; 0 disables aug")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--subjects", type=int, nargs="*", default=None,
                    help="subset of folds (e.g. 1 3 for a smoke test); default all 9")
    ap.add_argument("--save-probs", default="ens_loso8_ea_final.npz")
    ap.add_argument("--load-probs", default=None, help="re-print from a finished cache (no GPU)")
    args = ap.parse_args()

    if args.load_probs:
        _report(_eh.load_probs(args.load_probs))
        return

    dataset = "2a_ee_loso8_ea" if args.ea else "2a_ee_loso8"
    cfg, src = _eh._load_cfg("eegencoder", "2a_ee", args.study, args.trial)   # base name -> correct study
    cfg["batch_size"] = args.batch_size
    cfg["aug_mult"] = args.aug_mult
    cfg["aug"] = args.aug_mult > 0
    if args.lr is not None:
        cfg["lr"] = args.lr

    print("[loso8] EEGEncoder, ALL-8-subject train, final-epoch report")
    print(f"   dataset={dataset}  cfg={src}  "
          f"(batch={cfg['batch_size']}, aug_mult={cfg['aug_mult']}, epochs={args.epochs}, "
          f"seeds={args.seeds}, val_frac={LOSO8_VAL_FRAC})")

    store = _eh.train_all(
        ["eegencoder"], [dataset], {"eegencoder": cfg},
        args.seeds, args.epochs, args.subjects, save_path=args.save_probs)
    if args.save_probs:
        _eh.save_probs(store, args.save_probs)
    _report(store)


if __name__ == "__main__":
    main()
