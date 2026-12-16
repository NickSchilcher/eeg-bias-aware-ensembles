"""Batch E feature-based members (numpy/scipy + sklearn).

  ar_lda        per-channel autoregressive (AR) coefficients + LDA          (parametric time series)
  complexity_rf Higuchi FD + spectral entropy + line length + mobility + ZCR + RF  (nonlinear dynamics)
  hilbert_lda   Hilbert analytic-envelope band power (mu/beta) + LDA          (instantaneous amplitude)
  wavelet_svm   dyadic octave-band energy + RBF-SVM                          (wavelet-packet proxy)
  graph_rf      graph metrics (strength, weighted clustering) on a PLV graph + RF  (network features)

Each targets a representation none of the heavy/CNN members use. One-shot fits.
wavelet_svm uses an octave filter-bank energy in place of a true wavelet-packet transform to
avoid a PyWavelets dependency; the representation (multi-scale sub-band energy) is equivalent
in spirit.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba, make_classifier
from ._dsp import bandpass, SFREQ


# --------------------------------------------------------------- AR coefficients
def ar_coeffs(X, order=6):
    """Least-squares AR(order) coefficients per channel -> (N, C*order)."""
    X = np.asarray(X, dtype=np.float64)
    N, C, T = X.shape
    out = np.empty((N, C, order))
    for n in range(N):
        for c in range(C):
            s = X[n, c]
            D = np.column_stack([s[order - 1 - k: T - 1 - k] for k in range(order)])
            y = s[order:]
            coef, *_ = np.linalg.lstsq(D, y, rcond=None)
            out[n, c] = coef
    return out.reshape(N, C * order)


class _ARLDA(Member):
    def __init__(self, n_classes, order=6):
        self.n_classes = n_classes
        self.order = order

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.preprocessing import StandardScaler
        F = ar_coeffs(Xtr, self.order)
        self._scaler = StandardScaler().fit(F)
        self._clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(ar_coeffs(X, self.order)), self.n_classes)


# --------------------------------------------------------------- complexity / fractal
def _higuchi_fd(x, kmax=6):
    """Higuchi fractal dimension of a 1-D series."""
    N = len(x)
    Lk = []
    ks = []
    for k in range(1, kmax + 1):
        Lm = []
        for m in range(k):
            idx = np.arange(m, N, k)
            if len(idx) < 2:
                continue
            lm = np.abs(np.diff(x[idx])).sum() * (N - 1) / (len(idx) - 1) / k
            Lm.append(lm)
        if Lm:
            Lk.append(np.log(np.mean(Lm) + 1e-12)); ks.append(np.log(1.0 / k))
    if len(ks) < 2:
        return 1.0
    return float(np.polyfit(ks, Lk, 1)[0])


def complexity_features(X, sfreq=SFREQ, kmax=6):
    """(N,C,T) -> (N, 5*C): [Higuchi FD, spectral entropy, line length, mobility, ZCR] per channel."""
    from scipy.signal import welch
    X = np.asarray(X, dtype=np.float64)
    N, C, T = X.shape
    dx = np.diff(X, axis=-1)
    mobility = np.sqrt(dx.var(-1) / (X.var(-1) + 1e-12))
    line_len = np.abs(dx).sum(-1)
    zcr = (np.abs(np.diff(np.sign(X), axis=-1)) > 0).mean(-1)
    f, P = welch(X, fs=sfreq, nperseg=256, axis=-1)
    Pn = P / (P.sum(-1, keepdims=True) + 1e-12)
    spec_ent = -(Pn * np.log(Pn + 1e-12)).sum(-1)
    hfd = np.empty((N, C))
    for n in range(N):
        for c in range(C):
            hfd[n, c] = _higuchi_fd(X[n, c], kmax)
    return np.concatenate([hfd, spec_ent, np.log(line_len + 1e-12), mobility, zcr], axis=1)


class _ComplexityRF(Member):
    def __init__(self, n_classes, kmax=6):
        self.n_classes = n_classes
        self.kmax = kmax

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        F = complexity_features(Xtr, kmax=self.kmax)
        self._scaler = StandardScaler().fit(F)
        self._clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(complexity_features(X, kmax=self.kmax)), self.n_classes)


# --------------------------------------------------------------- Hilbert envelope
def _hilbert_power(X, bands):
    from scipy.signal import hilbert
    out = []
    for lo, hi in bands:
        env = np.abs(hilbert(bandpass(X, lo, hi), axis=-1))
        out.append(np.log(env.mean(-1) + 1e-12))          # (N,C) mean envelope power
    return np.concatenate(out, axis=1)


class _HilbertLDA(Member):
    def __init__(self, n_classes, bands=((8, 12), (12, 30)), clf="lda"):
        self.n_classes = n_classes
        self.bands = bands
        self._clf_name = clf

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        F = _hilbert_power(Xtr, self.bands)
        self._scaler = StandardScaler().fit(F)
        self._clf = make_classifier(self._clf_name).fit(self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(_hilbert_power(X, self.bands)), self.n_classes)


# --------------------------------------------------------------- wavelet (octave-band) energy
OCTAVE_BANDS = ((4, 8), (8, 16), (16, 32), (32, 40))


def _octave_energy(X, bands=OCTAVE_BANDS):
    out = []
    for lo, hi in bands:
        xb = bandpass(X, lo, hi)
        out.append(np.log((xb ** 2).mean(-1) + 1e-12))    # (N,C) sub-band energy
    return np.concatenate(out, axis=1)


class _WaveletSVM(Member):
    def __init__(self, n_classes, bands=OCTAVE_BANDS, clf="svm"):
        self.n_classes = n_classes
        self.bands = bands
        self._clf_name = clf

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        F = _octave_energy(Xtr, self.bands)
        self._scaler = StandardScaler().fit(F)
        self._clf = make_classifier(self._clf_name).fit(self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(_octave_energy(X, self.bands)), self.n_classes)


# --------------------------------------------------------------- graph metrics on PLV
def graph_features(X, lo=8.0, hi=30.0):
    """Node strength + Onnela weighted clustering coefficient per channel from a PLV graph."""
    from ._dsp import plv_matrices
    W = plv_matrices(X, lo, hi)                            # (N,C,C) in [0,1]
    N, C, _ = W.shape
    Wz = W.copy()
    for i in range(C):
        Wz[:, i, i] = 0.0
    strength = Wz.sum(-1)                                  # (N,C)
    Wcube = np.cbrt(Wz)
    tri = np.matmul(np.matmul(Wcube, Wcube), Wcube)        # (N,C,C)
    diag = np.diagonal(tri, axis1=1, axis2=2)              # (N,C)
    k = (Wz > 0).sum(-1)
    denom = k * (k - 1)
    clustering = np.where(denom > 0, diag / (denom + 1e-12), 0.0)
    return np.concatenate([strength, clustering], axis=1)


class _GraphRF(Member):
    def __init__(self, n_classes, lo=8.0, hi=30.0):
        self.n_classes = n_classes
        self.lo, self.hi = lo, hi

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        F = graph_features(Xtr, self.lo, self.hi)
        self._scaler = StandardScaler().fit(F)
        self._clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        return sklearn_proba(self._clf, self._scaler.transform(graph_features(X, self.lo, self.hi)), self.n_classes)


def build_ar_lda(spec, n_classes):
    return _ARLDA(n_classes, spec.get("order", 6))


def build_complexity_rf(spec, n_classes):
    return _ComplexityRF(n_classes, spec.get("kmax", 6))


def build_hilbert_lda(spec, n_classes):
    return _HilbertLDA(n_classes, spec.get("bands", ((8, 12), (12, 30))), spec.get("clf", "lda"))


def build_wavelet_svm(spec, n_classes):
    return _WaveletSVM(n_classes, spec.get("bands", OCTAVE_BANDS), spec.get("clf", "svm"))


def build_wavelet(spec, n_classes):
    return _WaveletSVM(n_classes, spec.get("bands", OCTAVE_BANDS), spec.get("clf", "rf"))


def build_hilbert(spec, n_classes):
    return _HilbertLDA(n_classes, spec.get("bands", ((8, 12), (12, 30))), spec.get("clf", "svm"))


def build_graph_rf(spec, n_classes):
    return _GraphRF(n_classes, spec.get("lo", 8), spec.get("hi", 30))
