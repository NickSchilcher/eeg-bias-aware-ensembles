"""Member registry — lazy, mirrors autosearch/registry.py's pattern.

Each entry maps a member name to (module_path, factory_name, default_spec). The module
is imported only when the member is built, so an optional dependency (pyriemann for MDM,
braindecode for the nets, ...) is required only if that member is actually used.

A factory has signature  factory(spec: dict, n_classes: int) -> member object
(see cheap_models/base.py for the member protocol).
"""
from __future__ import annotations
import importlib

# name -> (module, factory attribute, default spec)
_TANGENT = "autosearch.cheap_models.members.tangent"
_CSP = "autosearch.cheap_models.members.csp"
_SPECTRAL = "autosearch.cheap_models.members.spectral"
_TORCH = "autosearch.cheap_models.members.torch_member"
_ROCKET = "autosearch.cheap_models.members.rocket_esn"
_RIEM_X = "autosearch.cheap_models.members.riemann_extra"
_SPATIAL_X = "autosearch.cheap_models.members.spatial_extra"
_FEAT_X = "autosearch.cheap_models.members.features_extra"
_REGISTRY = {
    # Batch A — Riemannian / covariance-manifold + connectivity (cheap, decorrelated)
    "mdm":       ("autosearch.cheap_models.members.mdm", "build", {"estimator": "oas", "metric": "riemann"}),
    "ts_lr":     (_TANGENT, "build_ts_lr", {"lo": 8, "hi": 30, "estimator": "oas"}),
    "ts_svm":    (_TANGENT, "build_ts_svm", {"lo": 8, "hi": 30, "estimator": "oas"}),
    "fgmdm":     (_TANGENT, "build_fgmdm", {"lo": 8, "hi": 30, "estimator": "oas"}),
    "fbriemann": (_TANGENT, "build_fbriemann", {"estimator": "oas"}),
    "plv_lr":    ("autosearch.cheap_models.members.connectivity", "build_plv_lr", {"lo": 8, "hi": 30, "C": 0.3}),

    # Batch B — CSP / spectral / time-domain (MNE-free numpy/scipy + sklearn)
    "csp_lda":      (_CSP, "build_csp_lda", {"lo": 8, "hi": 30, "n_components": 4}),
    "csp_rf":       (_CSP, "build_csp_rf", {"lo": 8, "hi": 12, "n_components": 4}),
    "fbcsp_svm":    (_CSP, "build_fbcsp_svm", {"n_components": 2, "k": 32}),
    "csp_early_nb": (_CSP, "build_csp_early_nb", {"lo": 8, "hi": 30, "n_components": 4}),
    "bandpower_rf":  (_SPECTRAL, "build_bandpower_rf", {}),
    "bandpower_lda": (_SPECTRAL, "build_bandpower_lda", {}),
    "ratio_gbt":     (_SPECTRAL, "build_ratio_gbt", {"mu": (8, 12), "beta": (13, 30)}),
    "hjorth_rf":     ("autosearch.cheap_models.members.timedomain", "build_hjorth_rf", {}),

    # Batch C — compact neural nets (GPU; honest-epoch selection on val). epochs is the
    # main knob; the nets are small so 200 epochs is cheap vs the heavy models' 500.
    "eegnet_c":  (_TORCH, "build_eegnet", {"epochs": 200, "lr": 1e-3, "batch_size": 64}),
    "shallow_c": (_TORCH, "build_shallow", {"epochs": 200, "lr": 1e-3, "batch_size": 64}),
    "bigru_c":   (_TORCH, "build_bigru", {"epochs": 200, "lr": 1e-3, "batch_size": 64}),
    "tcn_c":     (_TORCH, "build_tcn", {"epochs": 200, "lr": 1e-3, "batch_size": 64}),

    # Batch E — 12 new decorrelated families (all CPU, self-contained)
    "rocket_lr":     (_ROCKET, "build_rocket_lr", {"n_kernels": 500}),
    "esn_lr":        (_ROCKET, "build_esn_lr", {"n_res": 200, "seq": 128}),
    "acm_ts":        (_RIEM_X, "build_acm_ts", {"order": 3, "tau": 8}),
    "lwf_ts_lr":     (_TANGENT, "build_ts_lr", {"lo": 8, "hi": 30, "estimator": "lwf"}),
    "spoc_lda":      (_SPATIAL_X, "build_spoc_lda", {"lo": 8, "hi": 30, "m": 2}),
    "cssp_lda":      (_SPATIAL_X, "build_cssp_lda", {"lo": 8, "hi": 30, "tau": 5}),
    "car_bp_lda":    (_SPATIAL_X, "build_car_bp_lda", {}),
    "ar_lda":        (_FEAT_X, "build_ar_lda", {"order": 6}),
    "complexity_rf": (_FEAT_X, "build_complexity_rf", {"kmax": 6}),
    "hilbert_lda":   (_FEAT_X, "build_hilbert_lda", {}),
    "wavelet_svm":   (_FEAT_X, "build_wavelet_svm", {}),
    "graph_rf":      (_FEAT_X, "build_graph_rf", {"lo": 8, "hi": 30}),

    # Batch D — time-frequency CNNs (GPU; TF transform computed inside the net)
    "stft_c":   (_TORCH, "build_stft_cnn", {"epochs": 150, "lr": 1e-3, "batch_size": 64}),
    "morlet_c": (_TORCH, "build_morlet_cnn", {"epochs": 150, "lr": 1e-3, "batch_size": 64}),

    # Batch F — 18 config variants (band / window / channel / classifier swaps; all CPU)
    "csp_lda_mu":    (_CSP, "build_csp", {"clf": "lda", "lo": 8, "hi": 12}),
    "csp_lda_beta":  (_CSP, "build_csp", {"clf": "lda", "lo": 13, "hi": 30}),
    "csp_svm":       (_CSP, "build_csp", {"clf": "svm", "lo": 8, "hi": 30}),
    "csp_rf_beta":   (_CSP, "build_csp", {"clf": "rf", "lo": 13, "hi": 30}),
    "csp_lda_early": (_CSP, "build_csp", {"clf": "lda", "lo": 8, "hi": 30, "window": [125, 625]}),
    "csp_lda_late":  (_CSP, "build_csp", {"clf": "lda", "lo": 8, "hi": 30, "window": [375, 875]}),
    "fbcsp_lda":     (_CSP, "build_fbcsp", {"clf": "lda"}),
    "fbcsp_rf":      (_CSP, "build_fbcsp", {"clf": "rf"}),
    "ts_lr_mu":      (_TANGENT, "build_ts", {"clf": "lr", "lo": 8, "hi": 12}),
    "ts_lr_beta":    (_TANGENT, "build_ts", {"clf": "lr", "lo": 13, "hi": 30}),
    "ts_knn":        (_TANGENT, "build_ts", {"clf": "knn", "lo": 8, "hi": 30}),
    "ts_lr_motor":   (_TANGENT, "build_ts", {"clf": "lr", "lo": 8, "hi": 30, "channels": "motor"}),
    "mdm_logeuclid": ("autosearch.cheap_models.members.mdm", "build", {"metric": "logeuclid"}),
    "bandpower_svm": (_SPECTRAL, "build_bandpower", {"clf": "svm"}),
    "bandpower_mlp": (_SPECTRAL, "build_bandpower", {"clf": "mlp"}),
    "bandpower_motor_rf": (_SPECTRAL, "build_bandpower", {"clf": "rf", "channels": "motor"}),
    "hilbert_svm":   (_FEAT_X, "build_hilbert", {"clf": "svm"}),
    "wavelet_rf":    (_FEAT_X, "build_wavelet", {"clf": "rf"}),
}


def register(name, module, factory="build", default_spec=None):
    _REGISTRY[name] = (module, factory, dict(default_spec or {}))


def available():
    return sorted(_REGISTRY)


def default_spec(name):
    if name not in _REGISTRY:
        raise KeyError(f"unknown member '{name}'. Known: {available()}")
    return dict(_REGISTRY[name][2])


def get_member(name, n_classes, spec=None):
    if name not in _REGISTRY:
        raise KeyError(f"unknown member '{name}'. Known: {available()}")
    module, factory, dflt = _REGISTRY[name]
    s = dict(dflt)
    if spec:
        s.update(spec)
    fn = getattr(importlib.import_module(module), factory)
    return fn(s, n_classes)


# ------------------------------------------------------------------ augmented top-10 members
# Augmented variants of the 10 best cheap members. Families: same-class mixup + additive
# Gaussian noise (S&R was considered but dropped); amount = synthetic/real multiplier in
# {1,2,3}. Names: "{base}__{family}{mult}" (e.g. ts_lr__noise2). Registered here (by string
# module path, imported lazily) so the runner CLI sees them exactly like batches A-F; the
# augmented module is imported only when such a member is actually built (no import cycle).
_AUG_TOP10 = ["acm_ts", "fbriemann", "fgmdm", "eegnet_c", "car_bp_lda",
              "lwf_ts_lr", "csp_lda_late", "ts_lr", "cssp_lda", "ts_svm"]
_AUG_FAMILIES = ["mixup", "noise"]
_AUG_MULTS = [1, 2, 3]
_AUG_MODULE = "autosearch.cheap_models.members.augmented"
for _b in _AUG_TOP10:
    for _f in _AUG_FAMILIES:
        for _m in _AUG_MULTS:
            register(f"{_b}__{_f}{_m}", _AUG_MODULE, "build_augmented",
                     {"base": _b, "family": _f, "mult": _m})
