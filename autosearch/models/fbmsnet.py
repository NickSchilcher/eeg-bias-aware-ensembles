"""
FBMSNet (Liu et al. 2022) — filter bank + multi-scale temporal conv + variance.

Reference result: 79.17% 4-class hold-out on BCIC-IV-2a. FBCNet's successor: it
keeps the filter-bank input and the variance aggregation, but inserts a MIXED-SCALE
temporal convolution stage before spatial filtering, so the network sees several
temporal receptive fields at once instead of relying on the bands alone.

Architecture:
  1. Filter bank input (same contract as FBCNet — bands folded into channels).
  2. Mixed depthwise temporal conv: the F feature maps are split into len(kernels)
     groups, each convolved with a DIFFERENT temporal kernel length, then
     concatenated. This is the "multi-scale" part — short kernels capture fast
     beta transients, long kernels capture slower mu envelope changes.
  3. Depthwise spatial conv over the EEG channel axis (per feature map).
  4. Variance (log-var) temporal aggregation, as in FBCNet.
  5. Linear head.

INPUT CONTRACT: X is (N, C, T) with C = n_bands * 22 (see datamod_fb.py); this
module reshapes to (N, n_bands, 22, T) internally. cfg["n_bands"] must match the
loader's N_BANDS (default 9).
"""
from __future__ import annotations
import torch
import torch.nn as nn

from .fbcnet import _Conv2dNorm, _LinearNorm, _VarLayer


class _MixedConv(nn.Module):
    """Mixed depthwise temporal convolution: split channels, one kernel size each."""
    def __init__(self, in_ch, out_ch, kernels=(15, 31, 63, 125)):
        super().__init__()
        n = len(kernels)
        if out_ch % n != 0:
            out_ch = (out_ch // n) * n or n
        self.out_ch = out_ch
        per = out_ch // n
        self.branches = nn.ModuleList([
            nn.Conv2d(in_ch, per, (1, k), padding=(0, k // 2), bias=False)
            for k in kernels
        ])

    def forward(self, x):
        outs = []
        T = x.shape[-1]
        for b in self.branches:
            y = b(x)
            if y.shape[-1] != T:            # even kernels can drift by one sample
                y = y[..., :T]
            outs.append(y)
        return torch.cat(outs, dim=1)


class FBMSNet(nn.Module):
    def __init__(self, n_chans, n_classes, n_samples, n_bands=9, F=36, D=2,
                 kernels=(15, 31, 63, 125), n_strides=4, dropout=0.5,
                 max_norm_spatial=2.0, max_norm_head=0.5):
        super().__init__()
        if n_chans % n_bands != 0:
            raise ValueError(
                f"n_chans ({n_chans}) not divisible by n_bands ({n_bands}); "
                f"cfg n_bands must match the loader's filter bank size")
        self.n_bands = n_bands
        self.eeg_chans = n_chans // n_bands

        self.mix = _MixedConv(n_bands, F, kernels)
        F = self.mix.out_ch
        self.bn1 = nn.BatchNorm2d(F)

        # depthwise spatial filtering over the EEG channel axis
        self.spatial = nn.Sequential(
            _Conv2dNorm(F, F * D, (self.eeg_chans, 1), groups=F, bias=False,
                        max_norm=max_norm_spatial),
            nn.BatchNorm2d(F * D),
            nn.SiLU(),
        )
        self.var = _VarLayer(n_strides)
        self.drop = nn.Dropout(dropout)
        self.head = _LinearNorm(F * D * n_strides, n_classes, max_norm=max_norm_head)

    def forward(self, x):
        B, C, T = x.shape
        x = x.reshape(B, self.n_bands, self.eeg_chans, T)   # (B, bands, 22, T)
        x = self.bn1(self.mix(x))                           # (B, F, 22, T)
        x = self.spatial(x)                                 # (B, F*D, 1, T)
        x = self.var(x)                                     # (B, F*D, 1, strides)
        x = self.drop(torch.flatten(x, start_dim=1))
        return self.head(x)


def build(cfg, n_chans, n_classes, n_samples):
    ks = cfg.get("kernels", (15, 31, 63, 125))
    if isinstance(ks, str):
        ks = tuple(int(v) for v in ks.split(","))
    return FBMSNet(n_chans, n_classes, n_samples,
                   n_bands=cfg.get("n_bands", 9),
                   F=cfg.get("F", 36),
                   D=cfg.get("D", 2),
                   kernels=tuple(ks),
                   n_strides=cfg.get("n_strides", 4),
                   dropout=cfg.get("dropout", 0.5),
                   max_norm_spatial=cfg.get("max_norm_spatial", 2.0),
                   max_norm_head=cfg.get("max_norm_head", 0.5))


def space(trial):
    return {
        "F": trial.suggest_categorical("F", [16, 36, 48]),
        "D": trial.suggest_int("D", 1, 3),
        "kernels": trial.suggest_categorical(
            "kernels", ["15,31,63,125", "7,15,31,63", "31,63,125,250"]),
        "n_strides": trial.suggest_categorical("n_strides", [2, 4, 8]),
        "dropout": trial.suggest_float("dropout", 0.2, 0.6),
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
    }


ENTRY = dict(kind="torch", build=build, space=space,
             defaults=dict(n_bands=9, F=36, D=2, kernels="15,31,63,125",
                           n_strides=4, dropout=0.5, lr=1e-3, weight_decay=1e-4,
                           aug=False, epochs=300, batch_size=64,
                           resample_to=None, use_ea=False),
             datasets=["2a_fb"])
