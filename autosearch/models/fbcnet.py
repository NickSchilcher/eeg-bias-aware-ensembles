"""
FBCNet (Mane et al. 2021) — filter-bank spatial filtering + variance aggregation.

Reference result: 76.20% 4-class on BCIC-IV-2a using the session hold-out protocol
(session T train, session E test) — i.e. EXACTLY our honest T->E protocol, which is
why this is the primary target model. See RESEARCH_next_models.md.

Architecture (faithful to the paper's design intent):
  1. Filter bank input: n_bands frequency-localized views of the signal. FBCNet
     deliberately OMITS learned temporal filters — the bands are handed to it.
  2. Spatial Convolution Block (SCB): a depthwise conv over the channel axis,
     applied SEPARATELY PER BAND, expanding each band to m spatial filters.
  3. Variance layer: the key contribution. Aggregates the time dimension by
     variance within temporal strides (log-var), which is far more data-efficient
     than flattening — this is what lets it train on ~288 trials.
  4. Linear head over the (n_bands * m * n_strides) feature vector.

INPUT CONTRACT (see datamod_fb.py): the harness passes X as (N, C, T) where the
filter bank has been folded into the channel axis, C = n_bands * 22. This module
reshapes back to (N, n_bands, 22, T) internally. cfg["n_bands"] MUST match the
loader's N_BANDS (default 9).
"""
from __future__ import annotations
import torch
import torch.nn as nn


class _Conv2dNorm(nn.Conv2d):
    """Conv2d with max-norm weight constraint (as used throughout the FBCNet paper)."""
    def __init__(self, *a, max_norm=2.0, **k):
        self.max_norm = max_norm
        super().__init__(*a, **k)

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


class _LinearNorm(nn.Linear):
    def __init__(self, *a, max_norm=0.5, **k):
        self.max_norm = max_norm
        super().__init__(*a, **k)

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


class _VarLayer(nn.Module):
    """Log-variance over each temporal stride. The paper's 'Variance layer'.

    Input  (B, F, 1, T)  ->  output (B, F, 1, n_strides)
    Variance (not mean/max) because band power IS the motor-imagery signal:
    ERD/ERS is a change in oscillatory power, so log-variance is the physically
    meaningful summary and needs no extra parameters to learn.
    """
    def __init__(self, n_strides=4, eps=1e-4):
        super().__init__()
        self.n_strides = n_strides
        self.eps = eps

    def forward(self, x):
        B, F, _, T = x.shape
        w = T // self.n_strides
        x = x[..., : w * self.n_strides]                 # drop remainder
        x = x.reshape(B, F, 1, self.n_strides, w)
        v = x.var(dim=-1, unbiased=False)                # (B, F, 1, n_strides)
        return torch.log(torch.clamp(v, min=self.eps))


class FBCNet(nn.Module):
    def __init__(self, n_chans, n_classes, n_samples, n_bands=9, m=32,
                 n_strides=4, eeg_chans=22, dropout=0.5, max_norm_spatial=2.0,
                 max_norm_head=0.5):
        super().__init__()
        if n_chans % n_bands != 0:
            raise ValueError(
                f"n_chans ({n_chans}) not divisible by n_bands ({n_bands}); "
                f"cfg n_bands must match the loader's filter bank size")
        self.n_bands = n_bands
        self.eeg_chans = n_chans // n_bands
        if eeg_chans and self.eeg_chans != eeg_chans:
            # informational only; derived value wins
            pass
        self.m = m

        # Spatial Convolution Block: depthwise over bands -> m spatial filters per band.
        # groups=n_bands keeps each band's spatial filtering independent.
        self.scb = nn.Sequential(
            _Conv2dNorm(n_bands, m * n_bands, (self.eeg_chans, 1), groups=n_bands,
                        bias=False, max_norm=max_norm_spatial),
            nn.BatchNorm2d(m * n_bands),
            nn.SiLU(),
        )
        self.var = _VarLayer(n_strides)
        self.drop = nn.Dropout(dropout)
        self.head = _LinearNorm(m * n_bands * n_strides, n_classes,
                                max_norm=max_norm_head)

    def forward(self, x):
        # (B, n_bands*eeg_chans, T) -> (B, n_bands, eeg_chans, T)
        B, C, T = x.shape
        x = x.reshape(B, self.n_bands, self.eeg_chans, T)
        x = self.scb(x)                     # (B, m*n_bands, 1, T)
        x = self.var(x)                     # (B, m*n_bands, 1, n_strides)
        x = self.drop(torch.flatten(x, start_dim=1))
        return self.head(x)


def build(cfg, n_chans, n_classes, n_samples):
    return FBCNet(n_chans, n_classes, n_samples,
                  n_bands=cfg.get("n_bands", 9),
                  m=cfg.get("m", 32),
                  n_strides=cfg.get("n_strides", 4),
                  dropout=cfg.get("dropout", 0.5),
                  max_norm_spatial=cfg.get("max_norm_spatial", 2.0),
                  max_norm_head=cfg.get("max_norm_head", 0.5))


def space(trial):
    return {
        "m": trial.suggest_categorical("m", [8, 16, 32]),
        "n_strides": trial.suggest_categorical("n_strides", [2, 4, 8]),
        "dropout": trial.suggest_float("dropout", 0.2, 0.6),
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
    }


ENTRY = dict(kind="torch", build=build, space=space,
             defaults=dict(n_bands=9, m=32, n_strides=4, dropout=0.5,
                           lr=1e-3, weight_decay=1e-4, aug=False,
                           epochs=300, batch_size=64,
                           resample_to=None, use_ea=False),
             datasets=["2a_fb"])
