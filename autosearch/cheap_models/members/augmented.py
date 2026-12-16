"""Augmented cheap members: wrap a base member with raw-trial data augmentation.

The wrapper augments ONLY the training trials; the real validation and test trials are
never touched. It then delegates to the base member built from the registry, so the honest
protocol and per-subject trial alignment are preserved and augmented members merge into
`stack_all.npz` exactly like the originals (aggregate.py asserts the alignment).

Two augmentation families, each producing round(N * multiplier) synthetic trials that are
appended to the real training set before the base member is fit:

  noise   additive Gaussian noise; per (trial, channel) sigma = noise_scale * that channel's
          std in the source trial, so the perturbation scales with each channel's amplitude.
  mixup   SAME-CLASS convex combination of two random trials, lam ~ Beta(alpha, alpha).
          Same-class keeps the label unambiguous (hard label = the shared class), which the
          classical hard-label learners (LDA / SVM / LR) require; standard cross-class mixup
          would need soft-label-aware base learners.

'amount' = multiplier (synthetic-to-real ratio); the sweep is multiplier in {1, 2, 3}.
Augmentation draws come from a generator seeded off the runner's per-seed numpy state, so
runs are reproducible and vary across --seeds (seed-averaging smooths the augmentation noise).
"""
from __future__ import annotations
import numpy as np

from ..base import Member
from ..registry import get_member, default_spec


# --------------------------------------------------------------------- augmentation families
def aug_noise(X, y, rng, multiplier=1.0, noise_scale=0.1):
    """Additive Gaussian noise; sigma scales with each channel's per-trial std."""
    X = np.asarray(X)
    if multiplier <= 0:
        return X[:0], np.asarray(y)[:0]
    N = X.shape[0]
    n_new = int(round(N * multiplier))
    idx = rng.integers(0, N, size=n_new)
    base = X[idx]
    sigma = base.std(axis=-1, keepdims=True) * noise_scale     # (n_new, C, 1)
    Xn = base + rng.standard_normal(base.shape) * sigma
    return Xn.astype(X.dtype), np.asarray(y)[idx].copy()


def aug_mixup(X, y, rng, multiplier=1.0, alpha=0.4):
    """Same-class convex combination of two random trials; label = the shared class."""
    X = np.asarray(X); y = np.asarray(y)
    if multiplier <= 0:
        return X[:0], y[:0]
    N, C, T = X.shape
    classes = np.unique(y)
    pools = {c: np.where(y == c)[0] for c in classes}
    n_new = int(round(N * multiplier))
    Xn = np.empty((n_new, C, T), dtype=X.dtype)
    yn = np.empty((n_new,), dtype=y.dtype)
    for i in range(n_new):
        c = classes[i % len(classes)]
        p = pools[c]
        a = p[rng.integers(0, len(p))]
        b = p[rng.integers(0, len(p))]
        lam = float(rng.beta(alpha, alpha))
        Xn[i] = (lam * X[a] + (1.0 - lam) * X[b]).astype(X.dtype)
        yn[i] = c
    return Xn, yn


_FAMILIES = {"noise": aug_noise, "mixup": aug_mixup}


# --------------------------------------------------------------------- wrapper member
class AugmentedMember(Member):
    """Augment Xtr with one family at a given multiplier, then fit a base registry member."""

    def __init__(self, n_classes, base_name, family, multiplier, base_spec,
                 noise_scale=0.1, alpha=0.4):
        if family not in _FAMILIES:
            raise ValueError(f"unknown augmentation family '{family}'. Known: {list(_FAMILIES)}")
        self.n_classes = n_classes
        self.base_name = base_name
        self.family = family
        self.multiplier = float(multiplier)
        self.base_spec = dict(base_spec)
        self.kw = {"noise_scale": noise_scale} if family == "noise" else {"alpha": alpha}
        self._base = None

    def _augment(self, Xtr, ytr, rng):
        Xtr = np.asarray(Xtr); ytr = np.asarray(ytr)
        Xa, ya = _FAMILIES[self.family](Xtr, ytr, rng, multiplier=self.multiplier, **self.kw)
        if len(Xa) == 0:
            return Xtr, ytr
        return (np.concatenate([Xtr, Xa.astype(Xtr.dtype)], axis=0),
                np.concatenate([ytr, ya], axis=0))

    def fit(self, Xtr, ytr, Xval=None, yval=None):
        # seed the augmentation rng from the runner's per-seed numpy state -> reproducible,
        # and different across --seeds so seed-averaging smooths the augmentation draws.
        rng = np.random.default_rng(int(np.random.randint(0, 2**31 - 1)))
        Xe, ye = self._augment(Xtr, ytr, rng)
        self._base = get_member(self.base_name, self.n_classes, self.base_spec)
        self._base.fit(Xe, ye, Xval, yval)
        return self

    def predict_proba(self, X):
        return self._base.predict_proba(X)

    def predict_final_proba(self, X):
        if hasattr(self._base, "predict_final_proba"):
            return self._base.predict_final_proba(X)
        return self._base.predict_proba(X)


# net-relevant keys that must reach the base member (e.g. eegnet_c) from the runner CLI
_PASSTHROUGH = ("epochs", "lr", "batch_size", "device", "weight_decay", "label_smoothing")


def build_augmented(spec, n_classes):
    """Factory. spec = {base, family, mult, [noise_scale], [alpha], + net passthrough}."""
    base_name = spec["base"]
    base_spec = dict(default_spec(base_name))
    for k in _PASSTHROUGH:
        if k in spec:
            base_spec[k] = spec[k]
    return AugmentedMember(
        n_classes, base_name=base_name, family=spec.get("family", "noise"),
        multiplier=spec.get("mult", 1.0), base_spec=base_spec,
        noise_scale=spec.get("noise_scale", 0.1), alpha=spec.get("alpha", 0.4),
    )


# --------------------------------------------------------------------- registration helper
AUG_TOP10 = ["acm_ts", "fbriemann", "fgmdm", "eegnet_c", "car_bp_lda",
             "lwf_ts_lr", "csp_lda_late", "ts_lr", "cssp_lda", "ts_svm"]
AUG_FAMILIES = ["mixup", "noise"]
AUG_MULTS = [1, 2, 3]
_AUG_MODULE = "autosearch.cheap_models.members.augmented"


def aug_member_name(base, family, mult):
    return f"{base}__{family}{mult}"


def aug_member_specs(bases=AUG_TOP10, families=AUG_FAMILIES, mults=AUG_MULTS):
    """Yield (name, spec) for every augmented member; used by registry.py to register them."""
    for base in bases:
        for fam in families:
            for m in mults:
                yield aug_member_name(base, fam, m), {"base": base, "family": fam, "mult": m}
