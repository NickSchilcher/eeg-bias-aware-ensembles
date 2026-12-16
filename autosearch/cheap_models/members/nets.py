"""Compact torch architectures for Batch C (self-contained, no braindecode dependency).

All modules take input x of shape (N, C, T) — the raw 2a_ee array — and reshape internally.
An AdaptiveAvgPool before each classifier head makes the flatten dimension independent of T,
so the same code works at any trial length. Kept small on purpose: these are the *cheap*
neural members, a fraction of EEGEncoder's size.

torch is imported at module top, so this module is only imported lazily (when a net member
is actually built) — the rest of cheap_models still imports with numpy alone.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    """Compact EEGNet-8,2 (depthwise-separable conv CNN)."""

    def __init__(self, n_chans, n_classes, n_samples, F1=8, D=2, kern=64, drop=0.25):
        super().__init__()
        F2 = F1 * D
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern), padding=(0, kern // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, (n_chans, 1), groups=F1, bias=False),   # depthwise spatial
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F2, F2, (1, 16), padding=(0, 8), groups=F2, bias=False),  # separable
            nn.Conv2d(F2, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(F2, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)                       # (N,1,C,T)
        x = self.block2(self.block1(x))
        return self.head(self.pool(x).flatten(1))


class ShallowConvNet(nn.Module):
    """Shallow FBCSP-style CNN: temporal conv, spatial conv, square, log-pool."""

    def __init__(self, n_chans, n_classes, n_samples, n_filt=40, drop=0.25):
        super().__init__()
        self.temporal = nn.Conv2d(1, n_filt, (1, 25), padding=(0, 12), bias=False)
        self.spatial = nn.Conv2d(n_filt, n_filt, (n_chans, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filt)
        self.pool = nn.AdaptiveAvgPool2d((1, 30))
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(n_filt * 30, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.bn(self.spatial(self.temporal(x)))
        x = x * x                                 # square
        x = torch.log(torch.clamp(self.pool(x), min=1e-6))
        return self.head(self.drop(x.flatten(1)))


class BiGRU(nn.Module):
    """Downsample time, then a bidirectional GRU over the sequence (recurrent temporal
    bias — decorrelated from attention/CNN)."""

    def __init__(self, n_chans, n_classes, n_samples, hidden=64, layers=2, seq=128, drop=0.25):
        super().__init__()
        self.seq = seq
        self.gru = nn.GRU(n_chans, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=drop if layers > 1 else 0.0)
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):
        x = F.adaptive_avg_pool1d(x, self.seq)    # (N, C, seq)
        x = x.transpose(1, 2)                     # (N, seq, C)
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])           # last timestep, both directions


class _TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, dilation, drop):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=pad, dilation=dilation), nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(cout, cout, k, padding=pad, dilation=dilation), nn.ReLU(), nn.Dropout(drop),
        )
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        y = self.net(x)
        if y.shape[-1] != x.shape[-1]:            # keep lengths aligned for the residual
            y = y[..., :x.shape[-1]]
        res = x if self.down is None else self.down(x)
        return F.relu(y + res)


class TCN(nn.Module):
    """Dilated temporal conv net (causal-ish, same-padding) over (N, C, T)."""

    def __init__(self, n_chans, n_classes, n_samples, hidden=32, k=7, dilations=(1, 2, 4, 8), drop=0.2):
        super().__init__()
        blocks, cin = [], n_chans
        for d in dilations:
            blocks.append(_TCNBlock(cin, hidden, k, d, drop))
            cin = hidden
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = self.tcn(x)                           # (N, hidden, T)
        return self.head(x.mean(dim=-1))          # global average pool over time


def make_eegnet(n_chans, n_classes, n_samples):
    return EEGNet(n_chans, n_classes, n_samples)


def make_shallow(n_chans, n_classes, n_samples):
    return ShallowConvNet(n_chans, n_classes, n_samples)


def make_bigru(n_chans, n_classes, n_samples):
    return BiGRU(n_chans, n_classes, n_samples)


def make_tcn(n_chans, n_classes, n_samples):
    return TCN(n_chans, n_classes, n_samples)
