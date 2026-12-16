"""Dummy member — pure numpy, no external deps. Used by the self-test to exercise the
harness plumbing without pyriemann/sklearn, and doubles as a minimal reference for how
to write a member (fit on Xtr, ignore val, return aligned softmax).

Nearest-class-mean on per-channel log-variance features; softmax over -distance.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, align_columns, softmax_from_scores


def _features(X):
    X = np.asarray(X, dtype=np.float64)          # (N, C, T)
    return np.log(X.var(axis=-1) + 1e-8)         # (N, C)


class DummyMember(Member):
    def __init__(self, n_classes):
        self.n_classes = n_classes

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        F = _features(Xtr)
        ytr = np.asarray(ytr)
        self._classes = sorted(int(c) for c in np.unique(ytr))
        self._means = np.stack([F[ytr == c].mean(0) for c in self._classes], 0)  # (K, C)
        return self

    def predict_proba(self, X):
        F = _features(X)                                          # (N, C)
        d = np.linalg.norm(F[:, None, :] - self._means[None], axis=2)  # (N, K)
        proba = softmax_from_scores(-d)
        return align_columns(proba, self._classes, self.n_classes)


def build(spec, n_classes):
    return DummyMember(n_classes)
