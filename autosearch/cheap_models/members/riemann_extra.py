"""Batch E Riemannian extras.

  acm_ts   Augmented Covariance Matrices: delay-embed the signal (order p, delay tau) so the
           covariance captures temporal as well as spatial structure, then tangent space + LR.
           A recent, cheap, strong 2a method distinct from plain-covariance Riemannian members.

(lwf_ts_lr — Ledoit-Wolf-shrinkage covariance + tangent + LR — is registered directly against
tangent.build_ts_lr with estimator='lwf'; no new class needed.)
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba
from ._dsp import bandpass


def augment(X, order, tau):
    """Delay-embed (N,C,T) -> (N, C*(order+1), T-order*tau) by stacking tau-shifted copies."""
    X = np.asarray(X, dtype=np.float64)
    N, C, T = X.shape
    Tn = T - order * tau
    parts = [X[:, :, i * tau: i * tau + Tn] for i in range(order + 1)]
    return np.concatenate(parts, axis=1)


class _ACM(Member):
    def __init__(self, n_classes, order=3, tau=8, lo=8.0, hi=30.0, estimator="oas", C_reg=0.3):
        self.n_classes = n_classes
        self.order, self.tau = order, tau
        self.lo, self.hi, self.estimator, self.C_reg = lo, hi, estimator, C_reg

    def _emb(self, X):
        return augment(bandpass(X, self.lo, self.hi), self.order, self.tau)

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        self._cov = Covariances(estimator=self.estimator)
        C = self._cov.fit_transform(self._emb(Xtr))
        self._ts = TangentSpace(metric="riemann").fit(C)
        F = self._ts.transform(C)
        self._scaler = StandardScaler().fit(F)
        self._clf = LogisticRegression(max_iter=2000, C=self.C_reg).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        C = self._cov.transform(self._emb(X))
        F = self._scaler.transform(self._ts.transform(C))
        return sklearn_proba(self._clf, F, self.n_classes)


def build_acm_ts(spec, n_classes):
    return _ACM(n_classes, spec.get("order", 3), spec.get("tau", 8),
                spec.get("lo", 8), spec.get("hi", 30), spec.get("estimator", "oas"), spec.get("C", 0.3))
