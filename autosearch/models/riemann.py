"""Filter-bank Riemannian tangent-space classifier (sklearn kind)."""
from __future__ import annotations
import numpy as np
import scipy.signal as sg
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

SFREQ = 250.0
BAND_SETS = {
    "fine": [(4,8),(8,12),(12,16),(16,20),(20,24),(24,30),(30,38),(8,30),(4,38)],
    "mi":   [(8,12),(12,16),(16,24),(8,30)],
    "broad":[(8,30)],
}


def _clf(name):
    if name == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return LogisticRegression(max_iter=1000, C=0.3)


class RiemannFB:
    def __init__(self, bands="fine", cov="oas", clf="lda"):
        self.bands = BAND_SETS[bands] if isinstance(bands, str) else bands
        self.cov, self.clf_name = cov, clf

    def _bp(self, x, lo, hi):
        b, a = sg.butter(4, [lo/(SFREQ/2), hi/(SFREQ/2)], btype="band")
        return sg.filtfilt(b, a, x, axis=-1)

    def _features(self, X, fit):
        feats = []
        if fit:
            self._ts = []
        for i, (lo, hi) in enumerate(self.bands):
            cov = Covariances(estimator=self.cov).fit_transform(self._bp(X, lo, hi))
            if fit:
                ts = TangentSpace(metric="riemann").fit(cov)
                self._ts.append(ts)
            feats.append(self._ts[i].transform(cov))
        return np.concatenate(feats, 1)

    def fit(self, X, y):
        F = self._features(X, fit=True)
        self.scaler = StandardScaler().fit(F)
        self.clf = _clf(self.clf_name).fit(self.scaler.transform(F), y)
        return self

    def predict(self, X):
        return self.clf.predict(self.scaler.transform(self._features(X, fit=False)))

    def predict_proba(self, X):
        Fx = self.scaler.transform(self._features(X, fit=False))
        if hasattr(self.clf, "predict_proba"):
            return self.clf.predict_proba(Fx)
        d = self.clf.decision_function(Fx)
        p = 1/(1+np.exp(-d))
        return np.stack([1-p, p], 1)


def build(cfg):
    return RiemannFB(cfg.get("bands","fine"), cfg.get("cov","oas"), cfg.get("clf","lda"))


def space(trial):
    return {
        "bands": trial.suggest_categorical("bands", ["fine","mi","broad"]),
        "cov":   trial.suggest_categorical("cov", ["oas","lwf"]),
        "clf":   trial.suggest_categorical("clf", ["lda","logreg"]),
        "use_ea": trial.suggest_categorical("use_ea", [False, True]),
    }


ENTRY = dict(kind="sklearn", build=build, space=space,
             defaults=dict(bands="fine", cov="oas", clf="lda", use_ea=False),
             datasets=["2b", "2b_1sess", "2a_ee", "2a_ee_bp"])
