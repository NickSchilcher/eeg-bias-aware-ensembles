"""Batch E random-feature members (numpy + sklearn).

  rocket_lr   ROCKET-style random convolutional kernels + PPV/max pooling -> Logistic Reg
  esn_lr      Echo State Network (fixed random reservoir) mean-state features -> Logistic Reg

Both use a large bank of *fixed random* transforms and train only a linear readout, so they
are cheap yet carry a completely different inductive bias from the CNN/Riemannian members.
One-shot fits (honest == final). Deterministic given the run seed.
"""
from __future__ import annotations
import numpy as np

from ..base import Member, sklearn_proba


# ----------------------------------------------------------------- ROCKET
def _dilated_conv(sig, w, dil, bias):
    """Valid 1-D convolution of (N,T) with kernel w at dilation dil, + bias -> (N, T')."""
    L = len(w)
    T = sig.shape[1]
    out_len = T - (L - 1) * dil
    if out_len <= 0:
        return np.full((sig.shape[0], 1), bias)
    acc = np.zeros((sig.shape[0], out_len))
    for i in range(L):
        acc += w[i] * sig[:, i * dil: i * dil + out_len]
    return acc + bias


class _Rocket(Member):
    def __init__(self, n_classes, n_kernels=500, C_reg=1.0):
        self.n_classes = n_classes
        self.n_kernels = n_kernels
        self.C_reg = C_reg

    def _make_kernels(self, n_chans, T, seed):
        rng = np.random.default_rng(seed)
        ks = []
        for _ in range(self.n_kernels):
            L = int(rng.choice([7, 9, 11]))
            w = rng.standard_normal(L); w -= w.mean()
            ch = int(rng.integers(n_chans))
            max_exp = np.log2(max((T - 1) / (L - 1), 1))
            dil = int(2 ** rng.uniform(0, max_exp))
            b = float(rng.uniform(-1, 1))
            ks.append((ch, w, max(dil, 1), b))
        return ks

    def _transform(self, X):
        feats = np.empty((len(X), 2 * len(self._kernels)), dtype=np.float64)
        for k, (ch, w, dil, b) in enumerate(self._kernels):
            conv = _dilated_conv(np.asarray(X[:, ch, :], dtype=np.float64), w, dil, b)
            feats[:, 2 * k] = (conv > 0).mean(1)          # PPV
            feats[:, 2 * k + 1] = conv.max(1)             # max
        return feats

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        X = np.asarray(Xtr, dtype=np.float64)
        self._kernels = self._make_kernels(X.shape[1], X.shape[2], seed=0)
        F = self._transform(X)
        self._scaler = StandardScaler().fit(F)
        self._clf = LogisticRegression(max_iter=2000, C=self.C_reg).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        F = self._scaler.transform(self._transform(np.asarray(X, dtype=np.float64)))
        return sklearn_proba(self._clf, F, self.n_classes)


# ----------------------------------------------------------------- ESN
def _downsample(X, target):
    """Block-mean (N,C,T) along time to (N,C,target)."""
    N, C, T = X.shape
    if T <= target:
        return X
    idx = np.linspace(0, T, target + 1).astype(int)
    return np.stack([X[:, :, idx[i]:idx[i + 1]].mean(2) for i in range(target)], axis=2)


class _ESN(Member):
    def __init__(self, n_classes, n_res=200, seq=128, leak=0.3, sr=0.9, in_scale=0.5, C_reg=1.0):
        self.n_classes = n_classes
        self.n_res, self.seq, self.leak = n_res, seq, leak
        self.sr, self.in_scale, self.C_reg = sr, in_scale, C_reg

    def _build_reservoir(self, n_chans, seed=0):
        rng = np.random.default_rng(seed)
        W = rng.standard_normal((self.n_res, self.n_res))
        mask = rng.random((self.n_res, self.n_res)) < 0.1     # 10% sparse
        W *= mask
        radius = np.max(np.abs(np.linalg.eigvals(W)))
        self._W = W * (self.sr / (radius + 1e-12))
        self._Win = rng.standard_normal((self.n_res, n_chans)) * self.in_scale

    def _states(self, X):
        Xd = _downsample(np.asarray(X, dtype=np.float64), self.seq)   # (N,C,seq)
        N = Xd.shape[0]
        x = np.zeros((N, self.n_res))
        acc = np.zeros((N, self.n_res))
        for t in range(Xd.shape[2]):
            u = Xd[:, :, t]                                            # (N,C)
            pre = u @ self._Win.T + x @ self._W.T
            x = (1 - self.leak) * x + self.leak * np.tanh(pre)
            acc += x
        return acc / Xd.shape[2]                                      # mean reservoir state

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        self._build_reservoir(np.asarray(Xtr).shape[1], seed=0)
        F = self._states(Xtr)
        self._scaler = StandardScaler().fit(F)
        self._clf = LogisticRegression(max_iter=2000, C=self.C_reg).fit(
            self._scaler.transform(F), np.asarray(ytr))
        return self

    def predict_proba(self, X):
        F = self._scaler.transform(self._states(X))
        return sklearn_proba(self._clf, F, self.n_classes)


def build_rocket_lr(spec, n_classes):
    return _Rocket(n_classes, spec.get("n_kernels", 500), spec.get("C", 1.0))


def build_esn_lr(spec, n_classes):
    return _ESN(n_classes, spec.get("n_res", 200), spec.get("seq", 128),
                spec.get("leak", 0.3), spec.get("sr", 0.9), spec.get("in_scale", 0.5), spec.get("C", 1.0))
