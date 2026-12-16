"""Batch B CSP members (spatial log-variance features).

  csp_lda       CSP (8-30) + shrinkage LDA               — the classic MI baseline
  csp_rf        CSP (mu 8-12) + Random Forest            — different band + tree classifier
  fbcsp_svm     Filter-bank CSP + mutual-info select + SVM — the canonical FBCSP pipeline
  csp_early_nb  CSP on an early window (0.5-2.5 s) + NB   — window + classifier variation

CSP is a spatial-filter representation; pairing it with different bands / classifiers /
windows gives cheap, moderately-decorrelated members. Heavy deps imported inside fit.
One-shot fits (honest == final).
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba, make_classifier
from ._dsp import bandpass, SFREQ
from ._csp import CSP

# 9x4 Hz filter bank for FBCSP
FB_BANDS = [(4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 36), (36, 40)]


class _CSPClf(Member):
    def __init__(self, n_classes, clf, lo, hi, n_components=4, window=None):
        self.n_classes = n_classes
        self._clf_name = clf
        self.lo, self.hi, self.n_components = lo, hi, n_components
        self.window = window          # (start_sample, stop_sample) or None

    def _build_clf(self):
        return make_classifier(self._clf_name)

    def _prep(self, X):
        if self.window is not None:
            X = X[..., self.window[0]:self.window[1]]
        return bandpass(X, self.lo, self.hi)

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        Xb = self._prep(Xtr)
        self._csp = CSP(self.n_components).fit(Xb, ytr)
        F = self._csp.transform(Xb)
        self._scaler = StandardScaler().fit(F)
        self._clf = self._build_clf().fit(self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        F = self._scaler.transform(self._csp.transform(self._prep(X)))
        return sklearn_proba(self._clf, F, self.n_classes)


class _FBCSP_SVM(Member):
    """Filter-bank CSP -> per-band log-var features -> mutual-info top-k -> RBF-SVM."""

    def __init__(self, n_classes, bands=FB_BANDS, n_components=2, k=32, clf="svm"):
        self.n_classes = n_classes
        self.bands, self.n_components, self.k = bands, n_components, k
        self._clf_name = clf

    def _features(self, X, fit, y=None):
        feats = []
        if fit:
            self._csps = []
        for i, (lo, hi) in enumerate(self.bands):
            Xb = bandpass(X, lo, hi)
            if fit:
                csp = CSP(self.n_components).fit(Xb, y)
                self._csps.append(csp)
            feats.append(self._csps[i].transform(Xb))
        return np.concatenate(feats, axis=1)

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        from sklearn.feature_selection import SelectKBest, mutual_info_classif
        ytr = np.asarray(ytr)
        F = self._features(Xtr, fit=True, y=ytr)
        self._scaler = StandardScaler().fit(F)
        Fs = self._scaler.transform(F)
        k = min(self.k, Fs.shape[1])
        self._sel = SelectKBest(mutual_info_classif, k=k).fit(Fs, ytr)
        self._clf = make_classifier(self._clf_name).fit(self._sel.transform(Fs), ytr)
        return self

    def predict_proba(self, X):
        Fs = self._scaler.transform(self._features(X, fit=False))
        return sklearn_proba(self._clf, self._sel.transform(Fs), self.n_classes)


def build_csp_lda(spec, n_classes):
    return _CSPClf(n_classes, "lda", spec.get("lo", 8), spec.get("hi", 30), spec.get("n_components", 4))


def build_csp_rf(spec, n_classes):
    return _CSPClf(n_classes, "rf", spec.get("lo", 8), spec.get("hi", 12), spec.get("n_components", 4))


def build_csp_early_nb(spec, n_classes):
    win = spec.get("window", (int(0.5 * SFREQ), int(2.5 * SFREQ)))   # 0.5-2.5 s
    return _CSPClf(n_classes, "nb", spec.get("lo", 8), spec.get("hi", 30),
                   spec.get("n_components", 4), window=win)


def build_fbcsp_svm(spec, n_classes):
    return _FBCSP_SVM(n_classes, spec.get("bands", FB_BANDS),
                      spec.get("n_components", 2), spec.get("k", 32), clf="svm")


# --- generic builders for Batch F config variants (any clf / band / window) ---
def build_csp(spec, n_classes):
    win = spec.get("window")
    return _CSPClf(n_classes, spec.get("clf", "lda"), spec.get("lo", 8), spec.get("hi", 30),
                   spec.get("n_components", 4), window=tuple(win) if win else None)


def build_fbcsp(spec, n_classes):
    return _FBCSP_SVM(n_classes, spec.get("bands", FB_BANDS),
                      spec.get("n_components", 2), spec.get("k", 32), clf=spec.get("clf", "lda"))
