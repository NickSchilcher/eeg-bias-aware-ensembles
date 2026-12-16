"""Released checkpoints carry model weights only, not EEG.

The original checkpoints written by `loso_tent`, `loso_sam` and `ensemble_honest --save-ckpt` also
stored each fold's preprocessed test trials (`Xte`, `yte`). Those are a derivative of BCI Competition
IV 2a, which is licensed CC BY-ND 4.0, so the released checkpoints have them removed
(`scripts/strip_checkpoint_data.py`) and record instead the dataset key needed to rebuild them. The
adaptation scripts call `fold_test()`, which uses the stored trials if present and otherwise rebuilds
them from `data/prepared/` with the same loader that produced them during training.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F

from . import datamod


def _prep(cfg, X):
    t = torch.tensor(np.asarray(X), dtype=torch.float32)
    rs = cfg.get("resample_to", None)
    if rs and t.shape[-1] != rs:
        t = F.interpolate(t, size=rs, mode="linear", align_corners=False)
    return t


def rebuild_test(dataset: str, cfg: dict, sid: str):
    """Prepped test tensor and labels for fold `sid` (e.g. 'A02'), exactly as at training time."""
    if dataset.startswith("2a_ee_loso8"):
        from . import loso8_eegencoder  # noqa: F401  (registers the 2a_ee_loso8[_ea] dataset keys)
    d = datamod.get_subject(dataset, int(sid[1:]), use_ea=bool(cfg.get("use_ea", False)),
                            val_strategy=cfg.get("val_strategy"))
    return _prep(cfg, d["Xte"]), np.asarray(d["yte"])


def fold_test(blob: dict, sid: str):
    """(Xte, yte) for one fold of a loaded checkpoint blob."""
    c = blob["folds"][sid]
    if "Xte" in c:
        return c["Xte"], c["yte"]
    if "dataset" not in blob:
        raise SystemExit("checkpoint has neither test trials nor a 'dataset' key; "
                         "re-create it with scripts/strip_checkpoint_data.py --dataset ...")
    return rebuild_test(blob["dataset"], blob["cfg"], sid)
