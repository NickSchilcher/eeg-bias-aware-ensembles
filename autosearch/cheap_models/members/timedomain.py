"""Batch B time-domain member: Hjorth parameters + Random Forest.

Hjorth activity / mobility / complexity are cheap descriptors of signal power and
spectral shape computed directly from the time series and its derivatives — a
representation unrelated to covariance, band-power, or CNN features, so it decorrelates
well. 3 values per channel -> 3*C features. One-shot fit.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba


def hjorth_features(X):
    """(N, C, T) -> (N, 3*C): [activity, mobility, complexity] per channel."""
    X = np.asarray(X, dtype=np.float64)
    dx = np.diff(X, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var0 = X.var(axis=-1)
    var1 = dx.var(axis=-1)
    var2 = ddx.var(axis=-1)
    activity = var0
    mobility = np.sqrt(var1 / (var0 + 1e-12))
    complexity = np.sqrt(var2 / (var1 + 1e-12)) / (mobility + 1e-12)
    return np.concatenate([np.log(activity + 1e-12), mobility, complexity], axis=1)


class _HjorthRF(Member):
    def __init__(self, n_classes):
        self.n_classes = n_classes

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        F = hjorth_features(Xtr)
        self._scaler = StandardScaler().fit(F)
        self._clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(hjorth_features(X)), self.n_classes)


def build_hjorth_rf(spec, n_classes):
    return _HjorthRF(n_classes)
