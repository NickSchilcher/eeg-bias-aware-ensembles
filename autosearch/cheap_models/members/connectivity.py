"""Batch A connectivity member: Phase-Locking Value + Logistic Regression.

PLV measures phase synchrony between channel pairs — a *connectivity* representation that
neither heavy model touches (EEGEncoder = temporal features, FBCNet = band-power spatial
filters), so it is among the most decorrelated cheap members. PLV matrices are not
guaranteed SPD, so we use the strict-upper-triangle entries as a plain feature vector
(C*(C-1)/2 = 231 features for 22 channels) rather than a tangent map.

One-shot fit (honest == final). scipy/sklearn imported inside fit.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba
from ._dsp import plv_matrices, upper_tri_features


class _PLVLogReg(Member):
    def __init__(self, n_classes, lo=8.0, hi=30.0, C=0.3):
        self.n_classes = n_classes
        self.lo, self.hi, self.C = lo, hi, C

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        F = upper_tri_features(plv_matrices(Xtr, self.lo, self.hi))
        self._scaler = StandardScaler().fit(F)
        self._clf = LogisticRegression(max_iter=2000, C=self.C).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        F = self._scaler.transform(upper_tri_features(plv_matrices(X, self.lo, self.hi)))
        return sklearn_proba(self._clf, F, self.n_classes)


def build_plv_lr(spec, n_classes):
    return _PLVLogReg(n_classes, spec.get("lo", 8), spec.get("hi", 30), spec.get("C", 0.3))
