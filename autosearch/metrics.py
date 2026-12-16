"""Standardized metrics — balanced accuracy is the primary search objective."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, cohen_kappa_score,
    f1_score, roc_auc_score,
)


def compute(y_true, y_pred, y_score=None, n_classes: int = 4) -> dict:
    """y_score: prob of positive class (binary) or (N,C) probs (multiclass), optional."""
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }
    if y_score is not None:
        try:
            if n_classes == 2:
                s = y_score[:, 1] if np.ndim(y_score) == 2 else y_score
                out["roc_auc"] = float(roc_auc_score(y_true, s))
            else:
                out["roc_auc"] = float(roc_auc_score(y_true, y_score,
                                                     multi_class="ovr", average="macro"))
        except Exception:
            out["roc_auc"] = None
    return out
