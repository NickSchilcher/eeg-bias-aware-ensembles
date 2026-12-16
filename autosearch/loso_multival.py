"""
LOSO multi-val  ->  SUBJECT-INDEPENDENT with a 2-3 INNER-VAL-SUBJECT selection signal.
=====================================================================================
A NEW, ADDITIVE experiment. It DOES NOT modify datamod.py, datamod_loso.py,
ensemble_honest.py, loso8_eegencoder.py, or any cache. It only reuses their code
and, at import, registers four new in-memory dataset keys by wrapping the
datamod_loso routing hooks (nothing on disk changes).

WHY
---
The original LOSO (datamod_loso.py) uses ONE inner-val subject. That single subject's
accuracy is anti-correlated with the test subject (r = -0.575 in ens_loso_ea_fast.npz),
so honest epoch/weight selection on it is worse than not selecting at all
(honest 66.6 < final 68.4). The fix is to make the honest selection signal an AVERAGE
over 2-3 held-out subjects, which de-noises the anti-correlation and is expected to
recover ~2 pts -- WITHOUT peeking (the val subjects are never the test subject).

This is the variant to use WHEN ENSEMBLING RESUMES: it restores a TRUSTWORTHY honest
signal for epoch selection AND for honest ensemble weight / stacker selection
(select_weight_on_val), which single-val made unreliable. For a single dominant model
with nothing to combine, loso8_eegencoder.py (all-8 train, final epoch) is simpler; use
THIS when >=2 members must be combined honestly.

SPLIT (per held-out test subject s*, the "fold"; K = --nval, default 2)
----------------------------------------------------------------------
  VAL   = the K cyclically-next subjects after s* (all != s*), both sessions pooled.
          The honest selection signal (epoch, weight, stacker), now averaged over K
          subjects instead of 1.
  TRAIN = the remaining 8-K subjects, both sessions pooled.
  TEST  = s*'s session E only (288), scored once. Same test definition as within-subject
          and the original LOSO, so numbers are comparable head-to-head.
  EA per-subject (transductive, unlabeled) on/off via the _ea key suffix -- identical
  recipe to datamod_loso.

  Trade-off made explicit: K val subjects cost K-1 extra TRAIN subjects vs the 1-val
  original (K=2 -> 6 train / 2 val; K=3 -> 5 train / 3 val). The bet (per the handoff)
  is that a de-noised honest selector outweighs the lost training subject. Compare the
  honest number here against loso8's final-epoch 68.4 and the 1-val honest 66.6.

DATASET KEYS registered (mirror datamod_loso naming, 'mv' = multi-val):
    2a_ee_losomv      EEGEncoder broadband, K-val, no EA
    2a_ee_losomv_ea   EEGEncoder broadband, K-val, EA
    2a_fb_losomv      FBCNet filter-bank,  K-val, no EA
    2a_fb_losomv_ea   FBCNet filter-bank,  K-val, EA
  K is set at runtime by --nval (module global LOSO_MV_NVAL); the cache filename
  (--save-probs) distinguishes K=2 from K=3 runs.

RUN (from desktop_handoff, env eegpt311; mirrors the ens_loso_ea_fast headline, 2 members):
    python -m autosearch.loso_multival --ea --nval 2 --epochs 120 --batch-size 128 \
        --aug-mult 1 --seeds 7 --weights 0.6 0.4 --weight-on-val 0.05 \
        --save-probs ens_losomv2_ea_fast.npz
    :: single dominant model only (no weight step needed):
    python -m autosearch.loso_multival --ea --nval 2 --models eegencoder \
        --epochs 120 --batch-size 128 --aug-mult 1 --seeds 7 --save-probs ens_losomv2_ea_ee.npz
    :: re-print from a finished cache (no GPU):
    python -m autosearch.loso_multival --load-probs ens_losomv2_ea_fast.npz --weights 0.6 0.4 --weight-on-val 0.05
"""
from __future__ import annotations
import argparse
import numpy as np

from . import datamod
from . import datamod_loso as _dl
from . import ensemble_honest as _eh
from .datamod_loso import _subject_all, _subject_testE, SUBJECTS

# Number of inner-val subjects. Set by --nval before train_all runs; every fold reads it.
LOSO_MV_NVAL = 2

# model name -> (representation, base study dataset for _load_cfg). Base name makes
# ensemble_honest._load_cfg's loso-suffix normaliser a no-op -> reads the correct study.
_MODEL_REP = {"eegencoder": ("ee", "2a_ee"), "fbcnet": ("fb", "2a_fb")}

_LOSOMV_KEYS = {
    "2a_ee_losomv":    ("ee", False),
    "2a_ee_losomv_ea": ("ee", True),
    "2a_fb_losomv":    ("fb", False),
    "2a_fb_losomv_ea": ("fb", True),
}


def _val_subjects(fold: int, k: int):
    """The K cyclically-next subjects after `fold`, all != fold, deterministic."""
    out, s = [], fold
    while len(out) < k:
        s = s + 1 if s < max(SUBJECTS) else min(SUBJECTS)
        if s != fold and s not in out:
            out.append(s)
    return out


def _get_subject_losomv(rep: str, fold: int, use_ea: bool = False, k: int | None = None, **_ignore):
    """K-inner-val subject-independent split for held-out test subject `fold`."""
    if k is None:
        k = LOSO_MV_NVAL
    val_s = _val_subjects(fold, k)
    train_s = [s for s in SUBJECTS if s != fold and s not in val_s]
    if not train_s:
        raise ValueError(f"nval={k} leaves no training subjects (fold {fold}); use nval<=7")

    def _pool(subs):
        Xs, ys = [], []
        for s in subs:
            X, y = _subject_all(s, rep, use_ea)
            Xs.append(X); ys.append(y)
        return np.concatenate(Xs, 0), np.concatenate(ys, 0)

    Xtr, ytr = _pool(train_s)
    Xval, yval = _pool(val_s)                             # K subjects, honest selection signal
    Xte, yte = _subject_testE(fold, rep, use_ea)          # test subject session E, scored once

    from .datamod_ee import N_CHANS, N_CLASSES
    from .datamod_fb import N_CHANS_FB
    n_chans = N_CHANS_FB if rep == "fb" else N_CHANS
    return {
        "Xtr": Xtr, "ytr": ytr,
        "Xval": Xval, "yval": yval,
        "Xte": Xte, "yte": yte,
        "n_chans": n_chans, "n_classes": N_CLASSES,
        "_losomv": {"test": fold, "val": val_s, "train": train_s, "nval": k},
    }


# ---------------------------------------------------------------------------
# Register the new keys by wrapping datamod_loso's routing hooks IN MEMORY.
# datamod.get_subject / datamod.subject_ids re-import these names on every call,
# so replacing the module attributes is enough; existing keys are untouched
# (delegated to the saved originals). Composes safely with loso8's wrapper too,
# whichever imports last, because each wrapper delegates unknown keys onward.
# ---------------------------------------------------------------------------
_orig_is_loso = _dl.is_loso
_orig_loso_spec = _dl.loso_spec
_orig_get_subject_loso = _dl.get_subject_loso


def _is_loso(dataset: str) -> bool:
    return dataset in _LOSOMV_KEYS or _orig_is_loso(dataset)


def _loso_spec(dataset: str):
    if dataset in _LOSOMV_KEYS:
        rep, ea = _LOSOMV_KEYS[dataset]
        return (rep + "mv", ea)               # encode multi-val mode in the rep hand-off
    return _orig_loso_spec(dataset)


def _get_subject_loso(rep: str, fold: int, use_ea: bool = False, **kw):
    if rep in ("eemv", "fbmv"):
        return _get_subject_losomv(rep[:2], fold, use_ea=use_ea, **kw)
    return _orig_get_subject_loso(rep, fold, use_ea=use_ea, **kw)


def register():
    _dl.is_loso = _is_loso
    _dl.loso_spec = _loso_spec
    _dl.get_subject_loso = _get_subject_loso
    # subject_ids_loso is dataset-agnostic (all 9 folds) -> reused unchanged.


register()


# ---------------------------------------------------------------------------
# Driver: reuse ensemble_honest.train_all / combine / select_weight_on_val /
# save_probs / load_probs. Torch members only (same as ensemble_honest); a
# Riemannian partner would go through the stack path, not this one.
# ---------------------------------------------------------------------------
def _paired(name, lst, n, cast):
    if len(lst) == 1:
        return [cast(lst[0])] * n
    if len(lst) != n:
        raise SystemExit(f"--{name} needs 1 or {n} values, got {len(lst)}")
    return [cast(x) for x in lst]


def _report(store, weights, weight_step):
    tag = "losomv(" + "+".join(f"{m}:{d}" for m, d in zip(store["models"], store["datasets"])) + ")"
    _eh._report(store, _eh.combine(store, weights), tag)
    if weight_step is not None and len(store["models"]) == 2:
        _eh._report_weight_on_val(store, _eh.select_weight_on_val(store, weight_step), tag)
    print("  (reference: 1-val honest 66.6 / final 68.4; loso8 all-8 final = run loso8_eegencoder)")


def main():
    ap = argparse.ArgumentParser(
        description="Subject-independent ensemble with a 2-3 inner-val-subject honest signal.")
    ap.add_argument("--models", nargs="+", default=["eegencoder", "fbcnet"],
                    help="torch members (default: eegencoder fbcnet)")
    ap.add_argument("--nval", type=int, default=2, help="number of inner-val subjects (2 or 3)")
    ap.add_argument("--ea", action="store_true", help="use Euclidean Alignment (_ea keys)")
    ap.add_argument("--study", default="peek_aug", help="config study for all models (default peek_aug)")
    ap.add_argument("--trials", nargs="+", default=None,
                    help="per-model trial # (-1=study best). Default: eegencoder 40, others -1")
    ap.add_argument("--weights", nargs="+", default=["0.6", "0.4"],
                    help="per-model fixed softmax weight (held fixed, not tuned on test)")
    ap.add_argument("--weight-on-val", type=float, default=0.05, metavar="STEP",
                    help="also report FULLY-honest number: pick one weight on pooled multi-val BAC")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--aug-mult", type=float, default=1.0, help="S&R aug amount; 0 disables aug")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--subjects", type=int, nargs="*", default=None, help="subset of folds (smoke test)")
    ap.add_argument("--save-probs", default=None)
    ap.add_argument("--load-probs", default=None, help="re-print from a finished cache (no GPU)")
    args = ap.parse_args()

    global LOSO_MV_NVAL
    LOSO_MV_NVAL = args.nval

    weights = args.weights
    if args.load_probs:
        store = _eh.load_probs(args.load_probs)
        _report(store, _paired("weights", weights, len(store["models"]), float), args.weight_on_val)
        return

    if not (1 <= args.nval <= 7):
        raise SystemExit("--nval must be 1..7 (2 or 3 recommended)")

    models = args.models
    for m in models:
        if m not in _MODEL_REP:
            raise SystemExit(f"unknown model '{m}' for losomv; known: {list(_MODEL_REP)}")
    datasets = [f"2a_{_MODEL_REP[m][0]}_losomv" + ("_ea" if args.ea else "") for m in models]
    trials = ([40 if m == "eegencoder" else -1 for m in models]
              if args.trials is None else _paired("trials", args.trials, len(models), int))

    cfgs, srcs = {}, {}
    for m, tn in zip(models, trials):
        cfgs[m], srcs[m] = _eh._load_cfg(m, _MODEL_REP[m][1], args.study, tn)   # base name -> correct study
        cfgs[m]["batch_size"] = args.batch_size
        cfgs[m]["aug_mult"] = args.aug_mult
        cfgs[m]["aug"] = args.aug_mult > 0
        if args.lr is not None:
            cfgs[m]["lr"] = args.lr

    print(f"[losomv] SUBJECT-INDEPENDENT, {args.nval}-inner-val-subject honest signal")
    for m, d in zip(models, datasets):
        print(f"   {m:12s} dataset={d:18s} cfg={srcs[m]} "
              f"(batch={cfgs[m]['batch_size']}, aug_mult={cfgs[m]['aug_mult']}, epochs={args.epochs})")
    print(f"   split per fold: {9-1-args.nval} train / {args.nval} val / 1 test subject(s); seeds={args.seeds}")

    store = _eh.train_all(models, datasets, cfgs, args.seeds, args.epochs, args.subjects,
                          save_path=args.save_probs)
    if args.save_probs:
        _eh.save_probs(store, args.save_probs)
    _report(store, _paired("weights", weights, len(models), float), args.weight_on_val)


if __name__ == "__main__":
    main()
