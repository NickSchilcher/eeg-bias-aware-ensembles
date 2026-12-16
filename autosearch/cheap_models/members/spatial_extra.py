"""Batch E spatial-filter / preprocessing members.

  spoc_lda    SPoC (Source Power Comodulation) one-vs-rest spatial filters + log band-power + LDA
  cssp_lda    CSSP: CSP on a delay-embedded signal (spatio-spectral patterns) + LDA
  car_bp_lda  Common-Average-Reference re-reference, then Welch band-power + LDA

Note on car_bp_lda: the intent (from the plan) was a surface-Laplacian / CSD re-reference. A
faithful CSD needs electrode coordinates, which the prepared 2a_ee arrays don't carry, so we
use CAR — a reference-scheme swap that still decorrelates a whole band-power sub-family. Swap
in a montage-based Laplacian later if positions become available.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba
from ._dsp import bandpass
from ._csp import CSP
from .riemann_extra import augment
from .spectral import _welch_power, SUB_BANDS


def _trace_norm_cov(x):
    c = x @ x.T
    return c / (np.trace(c) + 1e-12)


class _SPoC(Member):
    """One-vs-rest SPoC: filters maximising covariance between band-power and a class target."""

    def __init__(self, n_classes, lo=8.0, hi=30.0, m=2):
        self.n_classes = n_classes
        self.lo, self.hi, self.m = lo, hi, m

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from scipy.linalg import eigh
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.preprocessing import StandardScaler
        Xb = bandpass(Xtr, self.lo, self.hi)
        covs = np.stack([_trace_norm_cov(x) for x in Xb])          # (N,C,C)
        Cbar = covs.mean(0)
        y = np.asarray(ytr)
        self.classes_ = np.unique(y)
        filts = []
        for c in self.classes_:
            z = (y == c).astype(float)
            z = (z - z.mean()) / (z.std() + 1e-12)
            Cz = (z[:, None, None] * covs).mean(0)                 # power-comodulation cov
            w, v = eigh(Cz, Cbar)
            v = v[:, np.argsort(w)[::-1]]                          # largest comodulation first
            filts.append(v[:, :self.m].T)
        self._W = np.concatenate(filts, 0)                        # (n_classes*m, C)
        F = self._logvar(Xb)
        self._scaler = StandardScaler().fit(F)
        self._clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            self._scaler.transform(F), y)
        return self

    def _logvar(self, Xb):
        Z = np.matmul(self._W[None], Xb)                          # (N,F,T)
        v = Z.var(-1)
        return np.log(v + 1e-12)

    def predict_proba(self, X):
        F = self._scaler.transform(self._logvar(bandpass(X, self.lo, self.hi)))
        return sklearn_proba(self._clf, F, self.n_classes)


class _CSSP(Member):
    """CSP on a delay-embedded (order-1) signal -> LDA."""

    def __init__(self, n_classes, lo=8.0, hi=30.0, tau=5, n_components=4):
        self.n_classes = n_classes
        self.lo, self.hi, self.tau, self.n_components = lo, hi, tau, n_components

    def _emb(self, X):
        return augment(bandpass(X, self.lo, self.hi), order=1, tau=self.tau)

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.preprocessing import StandardScaler
        Xe = self._emb(Xtr)
        self._csp = CSP(self.n_components).fit(Xe, ytr)
        F = self._csp.transform(Xe)
        self._scaler = StandardScaler().fit(F)
        self._clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        F = self._scaler.transform(self._csp.transform(self._emb(X)))
        return sklearn_proba(self._clf, F, self.n_classes)


class _CARBandPowerLDA(Member):
    def __init__(self, n_classes):
        self.n_classes = n_classes

    @staticmethod
    def _car(X):
        X = np.asarray(X, dtype=np.float64)
        return X - X.mean(axis=1, keepdims=True)

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.preprocessing import StandardScaler
        F = _welch_power(self._car(Xtr), SUB_BANDS)
        self._scaler = StandardScaler().fit(F)
        self._clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        F = self._scaler.transform(_welch_power(self._car(X), SUB_BANDS))
        return sklearn_proba(self._clf, F, self.n_classes)


def build_spoc_lda(spec, n_classes):
    return _SPoC(n_classes, spec.get("lo", 8), spec.get("hi", 30), spec.get("m", 2))


def build_cssp_lda(spec, n_classes):
    return _CSSP(n_classes, spec.get("lo", 8), spec.get("hi", 30), spec.get("tau", 5), spec.get("n_components", 4))


def build_car_bp_lda(spec, n_classes):
    return _CARBandPowerLDA(n_classes)
