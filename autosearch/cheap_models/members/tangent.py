"""Batch A tangent-space / Riemannian members (pyriemann + sklearn).

All operate on the covariance manifold, so their errors decorrelate from the temporal-CNN
(EEGEncoder) and filter-bank-CNN (FBCNet) heavy models. One-shot fits (no epochs), so
honest == final. Heavy deps imported inside fit.

Members:
  ts_lr      single-band (8-30) covariance -> tangent space -> Logistic Regression
  ts_svm     single-band (8-30) covariance -> tangent space -> RBF-SVM (kernel combiner)
  fgmdm      Fisher-geodesic MDM (FGDA-filtered minimum distance to mean), 8-30
  fbriemann  filter-bank (mu/beta sub-bands) per-band tangent -> concat -> Logistic Reg
"""
from __future__ import annotations
import numpy as np

from ..base import Member, align_columns, softmax_from_scores, sklearn_proba, make_classifier
from ._dsp import bandpass

# mu/beta sub-bands for the filter-bank member (distinct from the existing top-level
# 'riemann' model's 9-band "fine" default, so this decorrelates rather than duplicates)
FB_BANDS = [(8, 12), (12, 16), (16, 24), (8, 30)]


class _TangentPipe(Member):
    """single-band covariance -> tangent space -> sklearn classifier.
    Optional `channels` selects a spatial subset (e.g. motor strip) before covariance."""

    def __init__(self, n_classes, clf, lo=8.0, hi=30.0, estimator="oas", channels=None):
        self.n_classes = n_classes
        self._clf_name = clf
        self.lo, self.hi, self.estimator = lo, hi, estimator
        self.channels = channels

    def _prep(self, X):
        if self.channels is not None:
            X = np.asarray(X)[:, self.channels, :]
        return bandpass(X, self.lo, self.hi)

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        from sklearn.preprocessing import StandardScaler
        self._cov = Covariances(estimator=self.estimator)
        C = self._cov.fit_transform(self._prep(Xtr))
        self._ts = TangentSpace(metric="riemann").fit(C)
        F = self._ts.transform(C)
        self._scaler = StandardScaler().fit(F)
        self._clf = make_classifier(self._clf_name).fit(self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        F = self._scaler.transform(self._ts.transform(self._cov.transform(self._prep(X))))
        return sklearn_proba(self._clf, F, self.n_classes)


class _FgMDM(Member):
    def __init__(self, n_classes, lo=8.0, hi=30.0, estimator="oas"):
        self.n_classes = n_classes
        self.lo, self.hi, self.estimator = lo, hi, estimator

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from pyriemann.estimation import Covariances
        from pyriemann.classification import FgMDM
        Xb = bandpass(Xtr, self.lo, self.hi)
        self._cov = Covariances(estimator=self.estimator)
        C = self._cov.fit_transform(Xb)
        self._clf = FgMDM(metric="riemann").fit(C, np.asarray(ytr))
        self._classes = list(self._clf.classes_)
        return self

    def predict_proba(self, X):
        C = self._cov.transform(bandpass(X, self.lo, self.hi))
        if hasattr(self._clf, "predict_proba"):
            try:
                p = self._clf.predict_proba(C)
                return align_columns(p, self._classes, self.n_classes)
            except Exception:
                pass
        d = self._clf.transform(C)                     # geodesic distances -> softmax(-d)
        return align_columns(softmax_from_scores(-d), self._classes, self.n_classes)


class _FBRiemann(Member):
    def __init__(self, n_classes, bands=FB_BANDS, estimator="oas"):
        self.n_classes = n_classes
        self.bands = bands
        self.estimator = estimator

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        self._cov, self._ts = [], []
        feats = []
        for lo, hi in self.bands:
            cov = Covariances(estimator=self.estimator)
            C = cov.fit_transform(bandpass(Xtr, lo, hi))
            ts = TangentSpace(metric="riemann").fit(C)
            self._cov.append(cov); self._ts.append(ts)
            feats.append(ts.transform(C))
        F = np.concatenate(feats, axis=1)
        self._scaler = StandardScaler().fit(F)
        self._clf = LogisticRegression(max_iter=1000, C=0.3).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        feats = []
        for (lo, hi), cov, ts in zip(self.bands, self._cov, self._ts):
            feats.append(ts.transform(cov.transform(bandpass(X, lo, hi))))
        F = self._scaler.transform(np.concatenate(feats, axis=1))
        return sklearn_proba(self._clf, F, self.n_classes)


def build_ts_lr(spec, n_classes):
    return _TangentPipe(n_classes, "lr", spec.get("lo", 8), spec.get("hi", 30), spec.get("estimator", "oas"))


def build_ts(spec, n_classes):
    """Generic tangent-space member for Batch F: any clf / band / channel subset."""
    from ._dsp import MOTOR_CHANNELS
    ch = spec.get("channels")
    if ch == "motor":
        ch = MOTOR_CHANNELS
    return _TangentPipe(n_classes, spec.get("clf", "lr"), spec.get("lo", 8), spec.get("hi", 30),
                        spec.get("estimator", "oas"), channels=ch)


def build_ts_svm(spec, n_classes):
    return _TangentPipe(n_classes, "svm", spec.get("lo", 8), spec.get("hi", 30), spec.get("estimator", "oas"))


def build_fgmdm(spec, n_classes):
    return _FgMDM(n_classes, spec.get("lo", 8), spec.get("hi", 30), spec.get("estimator", "oas"))


def build_fbriemann(spec, n_classes):
    return _FBRiemann(n_classes, spec.get("bands", FB_BANDS), spec.get("estimator", "oas"))
