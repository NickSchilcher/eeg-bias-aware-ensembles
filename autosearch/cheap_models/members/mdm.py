"""MDM — Minimum Distance to Riemannian Mean (Batch A reference member, Prompt 1).

The canonical cheap, decorrelated baseline: estimate a spatial covariance matrix per
trial, then classify by the geodesic distance to each class's Riemannian mean covariance.
No time-domain features, no epochs — it lives on the covariance manifold, which is exactly
why its errors decorrelate from the temporal-CNN (EEGEncoder) and filter-bank-CNN (FBCNet)
heavy models.

One-shot fit (no internal selection), so honest == final; val is ignored during fit and
only scored afterwards to fill the val softmax the stacker needs.

Probabilities: pyriemann's MDM exposes distances to each class centroid via `transform`.
We turn -distance into a softmax rather than relying on a specific pyriemann proba API,
so the member is robust across pyriemann versions.

Dependency (pyriemann) is imported inside fit, so this module imports with numpy alone.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, align_columns, softmax_from_scores


class MDMMember(Member):
    def __init__(self, n_classes, estimator="oas", metric="riemann"):
        self.n_classes = n_classes
        self.estimator = estimator      # covariance shrinkage estimator (oas/lwf/scm...)
        self.metric = metric            # riemannian metric for the class means

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from pyriemann.estimation import Covariances
        from pyriemann.classification import MDM
        Xtr = np.asarray(Xtr, dtype=np.float64)
        self._cov = Covariances(estimator=self.estimator)
        C = self._cov.fit_transform(Xtr)
        self._mdm = MDM(metric=self.metric)
        self._mdm.fit(C, np.asarray(ytr))
        self._classes = list(self._mdm.classes_)
        return self

    def predict_proba(self, X):
        C = self._cov.transform(np.asarray(X, dtype=np.float64))
        dist = self._mdm.transform(C)                 # (N, n_fitted_classes) geodesic distances
        proba = softmax_from_scores(-dist)            # closer centroid -> higher probability
        return align_columns(proba, self._classes, self.n_classes)


def build(spec, n_classes):
    return MDMMember(n_classes,
                     estimator=spec.get("estimator", "oas"),
                     metric=spec.get("metric", "riemann"))
