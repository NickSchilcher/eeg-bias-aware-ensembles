"""Member protocol + shared helpers for the cheap-model pool.

A *member* is any object with:

    fit(Xtr, ytr, Xval=None, yval=None) -> self
        Train on Xtr only. If the member does internal model selection (e.g. a net
        picking its epoch), it MUST use (Xval, yval) as the selection signal and never
        look at test. One-shot models (CSP+LDA, MDM, ...) simply ignore val.

    predict_proba(X) -> ndarray (N, n_classes)
        Class probabilities at the member's honestly-selected state. Rows sum to 1.

Optional:
    predict_final_proba(X) -> ndarray (N, n_classes)
        The "no selection at all" companion (e.g. a net's LAST-epoch output). Defaults
        to predict_proba (correct for one-shot models, where honest == final).

`Member` below is a convenience base that supplies `predict_final_proba` and the
column-alignment helper; subclassing it is optional (duck typing is enough).

Input convention: X is float32 (N, C, T) — the same array `datamod.get_subject`
returns for '2a_ee' (C=22, T=1125). Members that want a filter bank, a re-reference,
covariances, spectra, etc. derive it internally from this raw array, so every member
shares one trial/val/test order and the caches stay aligned.
"""
from __future__ import annotations
import numpy as np


def align_columns(proba: np.ndarray, fitted_classes, n_classes: int) -> np.ndarray:
    """Map a classifier's probability columns (ordered by `fitted_classes`) onto the
    full 0..n_classes-1 axis, inserting zero columns for any class absent from the
    training fold. Guarantees a consistent (N, n_classes) output across members and
    subjects even when a tiny fold happens to miss a class. Rows are renormalised.
    """
    proba = np.asarray(proba, dtype=np.float64)
    fitted = list(fitted_classes)
    if proba.shape[1] == n_classes and fitted == list(range(n_classes)):
        out = proba
    else:
        out = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
        for j, c in enumerate(fitted):
            c = int(c)
            if 0 <= c < n_classes:
                out[:, c] = proba[:, j]
    s = out.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return (out / s).astype(np.float32)


def softmax_from_scores(scores: np.ndarray) -> np.ndarray:
    """Numerically stable row-softmax; use to turn distances/decision-function values
    into probabilities (pass e.g. -distances for a distance-based classifier)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim == 1:                      # binary decision_function -> 2 columns
        scores = np.stack([-scores, scores], axis=1)
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def sklearn_proba(clf, X, n_classes: int) -> np.ndarray:
    """Uniform probability extraction from any fitted sklearn-style estimator:
    predict_proba if present, else softmax over decision_function, else one-hot of
    predict. Always returns aligned (N, n_classes)."""
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)
        classes = getattr(clf, "classes_", list(range(p.shape[1])))
        return align_columns(p, classes, n_classes)
    if hasattr(clf, "decision_function"):
        d = clf.decision_function(X)
        classes = getattr(clf, "classes_", list(range(n_classes)))
        p = softmax_from_scores(d)
        return align_columns(p, classes, n_classes)
    pred = np.asarray(clf.predict(X)).astype(int)
    p = np.zeros((len(pred), n_classes), dtype=np.float32)
    p[np.arange(len(pred)), np.clip(pred, 0, n_classes - 1)] = 1.0
    return p


def make_classifier(name):
    """Shared sklearn classifier factory (lazy imports) — used by the Batch B/F members so
    a member is just (representation) x (classifier name). All expose predict_proba or
    decision_function, which sklearn_proba turns into aligned softmax."""
    name = name.lower()
    if name == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "lr":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=2000, C=0.3)
    if name == "svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=15)
    if name == "nb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB()
    if name == "gbt":
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(random_state=0)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=0)
    raise ValueError(f"unknown classifier '{name}'")


class Member:
    """Optional convenience base. Subclasses set self.n_classes and implement
    fit/predict_proba; they get predict_final_proba for free."""

    n_classes: int = 0

    def fit(self, Xtr, ytr, Xval=None, yval=None):  # pragma: no cover - interface
        raise NotImplementedError

    def predict_proba(self, X):  # pragma: no cover - interface
        raise NotImplementedError

    def predict_final_proba(self, X):
        """No-selection companion. For one-shot models this equals predict_proba."""
        return self.predict_proba(X)
