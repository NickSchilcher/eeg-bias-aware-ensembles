"""ATCNet (conv block + sliding-window attention + TCN). torch kind."""
from __future__ import annotations
import torch, torch.nn as nn, torch.nn.functional as F


class _Conv2dNorm(nn.Conv2d):
    def __init__(self, *a, max_norm=1.0, **k):
        self.max_norm = max_norm; super().__init__(*a, **k)
    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


class _LinearNorm(nn.Linear):
    def __init__(self, *a, max_norm=0.25, **k):
        self.max_norm = max_norm; super().__init__(*a, **k)
    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, 2, 0, self.max_norm)
        return super().forward(x)


class _ConvBlock(nn.Module):
    def __init__(self, C, F1=16, D=2, kern=64, p=0.3):
        super().__init__(); F2 = F1*D
        self.temporal = nn.Conv2d(1, F1, (1, kern), padding="same", bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.spatial = _Conv2dNorm(F1, F2, (C, 1), groups=F1, bias=False, max_norm=1.0)
        self.bn2 = nn.BatchNorm2d(F2); self.pool1 = nn.AvgPool2d((1, 8)); self.d1 = nn.Dropout(p)
        self.sep_dw = nn.Conv2d(F2, F2, (1, 16), padding="same", groups=F2, bias=False)
        self.sep_pw = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2); self.pool2 = nn.AvgPool2d((1, 7)); self.d2 = nn.Dropout(p)
        self.F2 = F2
    def forward(self, x):
        x = self.bn1(self.temporal(x))
        x = self.d1(self.pool1(F.elu(self.bn2(self.spatial(x)))))
        x = self.d2(self.pool2(F.elu(self.bn3(self.sep_pw(self.sep_dw(x))))))
        return x.squeeze(2).transpose(1, 2)            # (B, Tc, F2)


class _TCNBlock(nn.Module):
    def __init__(self, ch, k=4, dil=1, p=0.3):
        super().__init__(); self.pad = (k-1)*dil
        self.c1 = nn.utils.weight_norm(nn.Conv1d(ch, ch, k, dilation=dil))
        self.c2 = nn.utils.weight_norm(nn.Conv1d(ch, ch, k, dilation=dil))
        self.drop = nn.Dropout(p)
    def _c(self, x, conv): return conv(F.pad(x, (self.pad, 0)))
    def forward(self, x):
        y = self.drop(F.elu(self._c(x, self.c1)))
        y = self.drop(F.elu(self._c(y, self.c2)))
        return F.elu(x + y)


class _TCN(nn.Module):
    def __init__(self, ch, depth=2, k=4, p=0.3):
        super().__init__()
        self.blocks = nn.ModuleList([_TCNBlock(ch, k, 2**i, p) for i in range(depth)])
    def forward(self, x):
        x = x.transpose(1, 2)
        for b in self.blocks: x = b(x)
        return x[:, :, -1]


class _Attn(nn.Module):
    def __init__(self, dim, heads=2, p=0.5):
        super().__init__(); self.norm = nn.LayerNorm(dim)
        self.mha = nn.MultiheadAttention(dim, heads, dropout=p, batch_first=True)
        self.drop = nn.Dropout(0.3)
    def forward(self, x):
        h = self.norm(x); a, _ = self.mha(h, h, h, need_weights=False)
        return x + self.drop(a)


class ATCNet(nn.Module):
    def __init__(self, n_chans, n_classes, n_windows=5, F1=16, D=2, kern=64,
                 tcn_depth=2, heads=2, p=0.3):
        super().__init__(); self.nw = n_windows
        self.conv = _ConvBlock(n_chans, F1, D, kern, p); F2 = self.conv.F2
        self.attn = nn.ModuleList([_Attn(F2, heads) for _ in range(n_windows)])
        self.tcn = nn.ModuleList([_TCN(F2, tcn_depth, 4, p) for _ in range(n_windows)])
        self.head = nn.ModuleList([_LinearNorm(F2, n_classes) for _ in range(n_windows)])
    def forward(self, x):
        seq = self.conv(x.unsqueeze(1)); Tc = seq.shape[1]; w = Tc - self.nw + 1
        out = 0
        for i in range(self.nw):
            h = self.attn[i](seq[:, i:i+w, :]); h = self.tcn[i](h)
            out = out + self.head[i](h)
        return out / self.nw


def build(cfg, n_chans, n_classes, n_samples):
    return ATCNet(n_chans, n_classes, n_windows=cfg.get("n_windows", 5),
                  F1=cfg.get("F1", 16), kern=cfg.get("kern", 64),
                  tcn_depth=cfg.get("tcn_depth", 2), p=cfg.get("dropout", 0.3))


def space(trial):
    return {
        "n_windows": trial.suggest_int("n_windows", 3, 6),
        "F1": trial.suggest_categorical("F1", [8, 16, 24]),
        "kern": trial.suggest_categorical("kern", [32, 64, 96]),
        "tcn_depth": trial.suggest_int("tcn_depth", 1, 3),
        "dropout": trial.suggest_float("dropout", 0.1, 0.5),
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "aug": trial.suggest_categorical("aug", [True, False]),
    }


ENTRY = dict(kind="torch", build=build, space=space,
             defaults=dict(n_windows=5, F1=16, kern=64, tcn_depth=2, dropout=0.3,
                           lr=1e-3, aug=True, epochs=500, batch_size=64,
                           resample_to=1024, use_ea=True),
             datasets=["2a_ee", "2a", "2b", "2b_1sess"])
