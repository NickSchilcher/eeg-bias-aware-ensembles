"""Common Spatial Patterns (CSP), multiclass one-vs-rest, numpy/scipy only.

Standard CSP: learn spatial filters that maximise the log-variance contrast between one
class and the rest, then use log-normalised band-power of the projected signals as features.
Implemented directly (a generalised eigenproblem) so Batch B needs no MNE dependency.

Feature dim = n_classes * n_components (top `n_components` filters per one-vs-rest problem).
Input X is (N, C, T); the caller is responsible for any band-pass / windowing beforehand.
"""
from __future__ import annotations
import numpy as np


def _avg_norm_cov(X):
    """Trace-normalised covariance averaged over trials -> (C, C)."""
    covs = np.empty((len(X), X.shape[1], X.shape[1]))
    for i, x in enumerate(X):
        c = x @ x.T
        covs[i] = c / (np.trace(c) + 1e-12)
    return covs.mean(0)


class CSP:
    def __init__(self, n_components=4):
        self.n_components = n_components

    def fit(self, X, y):
        from scipy.linalg import eigh
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        filters = []
        for c in self.classes_:
            c1 = _avg_norm_cov(X[y == c])
            c0 = _avg_norm_cov(X[y != c])
            w, v = eigh(c1, c1 + c0)                 # generalised: c1 v = w (c1+c0) v
            v = v[:, np.argsort(w)[::-1]]            # largest contrast first
            filters.append(v[:, :self.n_components].T)
        self.W = np.concatenate(filters, 0)          # (n_classes*n_components, C)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        Z = np.matmul(self.W[None], X)               # (N, F, T)
        var = Z.var(axis=-1)                         # (N, F)
        var /= var.sum(axis=1, keepdims=True) + 1e-12
        return np.log(var + 1e-12)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
