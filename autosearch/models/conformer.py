"""EEG-Conformer (Song et al. 2022) — conv tokenizer + transformer encoder. torch kind."""
from __future__ import annotations
import torch, torch.nn as nn


class _PatchEmbed(nn.Module):
    def __init__(self, n_chans, dim=40, kern=25, pool=75, stride=15, p=0.3):
        super().__init__()
        self.temporal = nn.Conv2d(1, dim, (1, kern), padding=(0, kern // 2))
        self.spatial = nn.Conv2d(dim, dim, (n_chans, 1))
        self.bn = nn.BatchNorm2d(dim); self.act = nn.ELU()
        self.pool = nn.AvgPool2d((1, pool), stride=(1, stride)); self.drop = nn.Dropout(p)
    def forward(self, x):
        x = self.act(self.bn(self.spatial(self.temporal(x.unsqueeze(1)))))
        x = self.drop(self.pool(x))                       # (B, dim, 1, T')
        return x.squeeze(2).transpose(1, 2)               # (B, T', dim)


class Conformer(nn.Module):
    def __init__(self, n_chans, n_classes, n_samples, dim=40, depth=4, heads=5,
                 kern=25, p=0.3):
        super().__init__()
        self.embed = _PatchEmbed(n_chans, dim, kern, p=p)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, p, batch_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, depth)
        with torch.no_grad():
            t = self.embed(torch.zeros(1, n_chans, n_samples)).shape[1]
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(dim * t, 128), nn.ELU(),
                                  nn.Dropout(0.5), nn.Linear(128, n_classes))
    def forward(self, x):
        return self.head(self.enc(self.embed(x)))


def build(cfg, n_chans, n_classes, n_samples):
    return Conformer(n_chans, n_classes, n_samples, dim=cfg.get("dim", 40),
                     depth=cfg.get("depth", 4), heads=cfg.get("heads", 5),
                     kern=cfg.get("kern", 25), p=cfg.get("dropout", 0.3))


def space(trial):
    return {
        "dim": trial.suggest_categorical("dim", [20, 40]),
        "depth": trial.suggest_int("depth", 2, 6),
        "heads": trial.suggest_categorical("heads", [2, 4, 5]),
        "kern": trial.suggest_categorical("kern", [15, 25, 51]),
        "dropout": trial.suggest_float("dropout", 0.2, 0.5),
        "lr": trial.suggest_float("lr", 2e-4, 2e-3, log=True),
        "aug": trial.suggest_categorical("aug", [True, False]),
    }


# NOTE: heads must divide dim. The default (dim=40, heads=5) is valid; if a trial
# samples dim=20 with heads=4/2 that is also valid. dim=20/heads=5 -> invalid and
# the trial will raise; the search driver catches and prunes such trials.
ENTRY = dict(kind="torch", build=build, space=space,
             defaults=dict(dim=40, depth=4, heads=5, kern=25, dropout=0.3,
                           lr=5e-4, aug=True, epochs=500, batch_size=64,
                           resample_to=1024, use_ea=True),
             datasets=["2a_ee", "2a", "2b", "2b_1sess"])
