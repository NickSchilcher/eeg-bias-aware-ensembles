"""Batch B spectral (frequency-domain) members.

  bandpower_rf   Welch band-power per channel (theta/mu/beta sub-bands) + Random Forest
  bandpower_lda  same features + shrinkage LDA
  ratio_gbt      log(mu/beta) power ratio per channel + Gradient-Boosted Trees

Frequency-domain features are decorrelated from the temporal-CNN heavy model; pairing them
with tree / linear / boosting classifiers spreads the errors further. One-shot fits.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba, make_classifier
from ._dsp import SFREQ

SUB_BANDS = [(4, 8), (8, 10), (10, 12), (12, 16), (16, 20), (20, 24), (24, 30), (30, 38)]


def _welch_power(X, bands, sfreq=SFREQ):
    """Mean PSD within each band, per channel -> log power (N, C*len(bands))."""
    from scipy.signal import welch
    f, P = welch(np.asarray(X, dtype=np.float64), fs=sfreq, nperseg=256, axis=-1)  # (N,C,F)
    out = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out.append(P[:, :, m].mean(axis=2))          # (N, C)
    F = np.concatenate(out, axis=1)
    return np.log(F + 1e-12)


def _band_power(X, lo, hi, sfreq=SFREQ):
    from scipy.signal import welch
    f, P = welch(np.asarray(X, dtype=np.float64), fs=sfreq, nperseg=256, axis=-1)
    m = (f >= lo) & (f < hi)
    return P[:, :, m].mean(axis=2)                    # (N, C)


class _BandPowerClf(Member):
    def __init__(self, n_classes, clf, bands=SUB_BANDS, channels=None):
        self.n_classes = n_classes
        self._clf_name = clf
        self.bands = bands
        self.channels = channels

    def _feat(self, X):
        if self.channels is not None:
            X = np.asarray(X)[:, self.channels, :]
        return _welch_power(X, self.bands)

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        F = self._feat(Xtr)
        self._scaler = StandardScaler().fit(F)
        self._clf = make_classifier(self._clf_name).fit(self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(self._feat(X)), self.n_classes)


class _RatioGBT(Member):
    def __init__(self, n_classes, mu=(8, 12), beta=(13, 30)):
        self.n_classes = n_classes
        self.mu, self.beta = mu, beta

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import GradientBoostingClassifier
        F = self._feat(Xtr)
        self._scaler = StandardScaler().fit(F)
        self._clf = GradientBoostingClassifier(random_state=0).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def _feat(self, X):
        mu = _band_power(X, *self.mu)
        beta = _band_power(X, *self.beta)
        return np.log((mu + 1e-12) / (beta + 1e-12))   # (N, C) log mu/beta ratio

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(self._feat(X)), self.n_classes)


def build_bandpower_rf(spec, n_classes):
    return _BandPowerClf(n_classes, "rf", spec.get("bands", SUB_BANDS))


def build_bandpower_lda(spec, n_classes):
    return _BandPowerClf(n_classes, "lda", spec.get("bands", SUB_BANDS))


def build_ratio_gbt(spec, n_classes):
    return _RatioGBT(n_classes, spec.get("mu", (8, 12)), spec.get("beta", (13, 30)))


def build_bandpower(spec, n_classes):
    """Generic band-power member for Batch F: any clf / channel subset."""
    from ._dsp import MOTOR_CHANNELS
    ch = spec.get("channels")
    if ch == "motor":
        ch = MOTOR_CHANNELS
    return _BandPowerClf(n_classes, spec.get("clf", "lda"), spec.get("bands", SUB_BANDS), channels=ch)
