"""
EEGEncoder (Liao et al., Scientific Reports 2025) for the autosearch harness.

Faithful reimplementation of the AUTHORS' RELEASED CODE (github.com/BlackCattt9/
EEGEncoder, main.py), which differs from the paper figures. From the source:
  * The "sliding windows" are actually N PARALLEL DROPOUT BRANCHES over the full
    conv-block sequence (an internal ensemble), not temporal slices.
  * Each branch fuses a TCN (last timestep) with a "stable transformer" -- a
    LLaMA-style decoder (RMSNorm pre-norm, rotary positions, SwiGLU MLP, causal
    attention), mean-pooled over time. tcn_out + trm_out -> linear head.
  * Branch logits are averaged.

Adapted for autosearch (differences, all intentional):
  * forward returns LOGITS -- the engine applies cross-entropy / softmax. The
    source applied softmax inside the model.
  * The transformer is self-contained (RMSNorm + RoPE + SwiGLU + causal), so the
    model needs only torch -- no HuggingFace `transformers` / vendored lma.py.
  * The source's manual L2 (conv wd 0.009, dense wd 0.5) and label smoothing live
    in its train loop; here regularization is via optimizer weight_decay + dropout.
  * TCN convs use causal padding (length-preserving) so Optuna can vary kernel /
    depth without underflowing the short (~20-step) conv-block sequence.

Contract: build(cfg,n_chans,n_classes,n_samples) -> nn.Module,
          forward (B, C, T) -> logits (B, n_classes).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------- conv downsampler ----------------------------- #
class _ConvBlock(nn.Module):
    """EEGNet-style projector from main.py. (B,1,C,T) -> (B, Tc, F2)."""
    def __init__(self, in_chans, F1=16, D=2, kern=64, pool2=7, p=0.3):
        super().__init__()
        F2 = F1 * D
        self.conv1 = nn.Conv2d(1, F1, (kern, 1), padding="same", bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.depthwise = nn.Conv2d(F1, F2, (1, in_chans), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F2)
        self.pool1 = nn.AvgPool2d((8, 1))
        self.drop1 = nn.Dropout(p)
        self.conv2 = nn.Conv2d(F2, F2, (16, 1), padding="same", bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((pool2, 1))
        self.drop2 = nn.Dropout(p)
        self.F2 = F2

    def forward(self, x):                        # x (B,1,C,T)
        x = x.permute(0, 1, 3, 2)                # (B,1,T,C)
        x = self.bn1(self.conv1(x))              # (B,F1,T,C)
        x = F.elu(self.bn2(self.depthwise(x)))   # (B,F2,T,1)
        x = self.drop1(self.pool1(x))            # (B,F2,T/8,1)
        x = F.elu(self.bn3(self.conv2(x)))
        x = self.drop2(self.pool2(x))            # (B,F2,Tc,1)
        return x[:, :, :, 0].permute(0, 2, 1)    # (B, Tc, F2)


# ----------------------------- causal TCN ----------------------------- #
class _Chomp(nn.Module):
    def __init__(self, n): super().__init__(); self.n = n
    def forward(self, x): return x[:, :, :-self.n].contiguous() if self.n else x


class _CausalConv(nn.Module):
    def __init__(self, ci, co, k, dil=1, p=0.3, act=nn.SiLU):
        super().__init__()
        pad = (k - 1) * dil
        self.net = nn.Sequential(
            nn.Conv1d(ci, co, k, padding=pad, dilation=dil), _Chomp(pad),
            nn.BatchNorm1d(co), act(), nn.Dropout(p))
    def forward(self, x): return self.net(x)


class _TCN(nn.Module):
    """SiLU stem (2 causal convs) + (depth-1) dilated causal residual blocks.
    Returns the LAST timestep feature -> (B, ch)."""
    def __init__(self, ch, depth=2, k=4, p=0.3):
        super().__init__()
        self.stem = nn.Sequential(_CausalConv(ch, ch, k, 1, p, nn.SiLU),
                                  _CausalConv(ch, ch, k, 1, p, nn.SiLU))
        self.blocks = nn.ModuleList()
        for i in range(max(0, depth - 1)):
            dil = 2 ** (i + 1)
            self.blocks.append(nn.Sequential(
                _CausalConv(ch, ch, k, dil, p, nn.ReLU),
                _CausalConv(ch, ch, k, dil, p, nn.ReLU)))

    def forward(self, x):                        # x (B, T, ch)
        out = self.stem(x.transpose(1, 2))       # (B, ch, T)
        res = out
        for blk in self.blocks:
            out = F.relu(blk(out) + res); res = out
        return out[:, :, -1]                     # (B, ch)


# ----------------------------- stable transformer (LLaMA-style) ----------------------------- #
class _RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.w = nn.Parameter(torch.ones(d)); self.eps = eps
    def forward(self, x):
        n = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return self.w * (x * n)


def _rope(x, cos, sin):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


class _Attn(nn.Module):
    def __init__(self, d, heads, p=0.3):
        super().__init__()
        self.h = heads; self.hd = d // heads
        self.q = nn.Linear(d, d, bias=False); self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False); self.o = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(p)
    def forward(self, x, cos, sin, mask):
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.h, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, self.hd).transpose(1, 2)
        q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd) + mask
        att = self.drop(att.softmax(-1))
        y = (att @ v).transpose(1, 2).reshape(B, T, D)
        return self.o(y)


class _SwiGLU(nn.Module):
    def __init__(self, d, hidden, p=0.3):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(p)
    def forward(self, x):
        return self.down(self.drop(F.silu(self.gate(x))) * self.up(x))


class _Layer(nn.Module):
    def __init__(self, d, heads, p=0.3):
        super().__init__()
        self.n1 = _RMSNorm(d); self.attn = _Attn(d, heads, p)
        self.n2 = _RMSNorm(d); self.mlp = _SwiGLU(d, d, p)   # intermediate = d (source: F2*1)
    def forward(self, x, cos, sin, mask):
        x = x + self.attn(self.n1(x), cos, sin, mask)
        x = x + self.mlp(self.n2(x))
        return x


class _StableTransformer(nn.Module):
    """Pre-norm LLaMA-style decoder over continuous embeddings (B, T, d)."""
    def __init__(self, d, layers=2, heads=2, p=0.3, max_T=512):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(d, heads, p) for _ in range(layers)])
        self.norm = _RMSNorm(d)
        hd = d // heads
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        freqs = torch.outer(torch.arange(max_T).float(), inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None], persistent=False)

    def forward(self, x):                        # (B, T, d)
        T = x.shape[1]
        cos, sin = self.cos[:, :, :T], self.sin[:, :, :T]
        mask = torch.full((T, T), float("-inf"), device=x.device, dtype=x.dtype).triu(1)
        for lyr in self.layers:
            x = lyr(x, cos, sin, mask)
        return self.norm(x)


# ----------------------------- EEGEncoder ----------------------------- #
class EEGEncoder(nn.Module):
    def __init__(self, n_chans, n_classes, n_windows=5, F1=16, D=2, kern=64,
                 eeg_dropout=0.3, tcn_depth=2, tcn_kern=4, tcn_dropout=0.3,
                 trm_layers=2, trm_heads=2, branch_dropout=0.3):
        super().__init__()
        self.nw = n_windows
        self.conv = _ConvBlock(n_chans, F1, D, kern, 7, eeg_dropout)
        F2 = self.conv.F2
        assert F2 % trm_heads == 0, f"F2={F2} not divisible by trm_heads={trm_heads}"
        self.bdrop = nn.Dropout(branch_dropout)
        self.tcn = nn.ModuleList([_TCN(F2, tcn_depth, tcn_kern, tcn_dropout) for _ in range(n_windows)])
        self.trm = nn.ModuleList([_StableTransformer(F2, trm_layers, trm_heads, branch_dropout)
                                  for _ in range(n_windows)])
        self.head = nn.ModuleList([nn.Linear(F2, n_classes) for _ in range(n_windows)])

    def forward(self, x):                        # x (B, C, T)
        seq = self.conv(x.unsqueeze(1))          # (B, Tc, F2)
        out = 0
        for i in range(self.nw):
            h = self.bdrop(seq)                  # independent dropout per branch
            tcn_out = self.tcn[i](h)             # (B, F2)
            trm_out = self.trm[i](h).mean(1)     # (B, F2)
            fused = tcn_out + F.dropout(trm_out, 0.3, self.training)
            out = out + self.head[i](fused)
        return out / self.nw                     # logits (B, n_classes)


# ----------------------------- autosearch hooks ----------------------------- #
def build(cfg, n_chans, n_classes, n_samples):
    return EEGEncoder(
        n_chans, n_classes,
        n_windows=cfg.get("n_windows", 5),
        F1=cfg.get("F1", 16), D=cfg.get("D", 2), kern=cfg.get("kern", 64),
        eeg_dropout=cfg.get("eeg_dropout", 0.3),
        tcn_depth=cfg.get("tcn_depth", 2), tcn_kern=cfg.get("tcn_kern", 4),
        tcn_dropout=cfg.get("tcn_dropout", 0.3),
        trm_layers=cfg.get("trm_layers", 2), trm_heads=cfg.get("trm_heads", 2),
        branch_dropout=cfg.get("branch_dropout", 0.3))


def space(trial):
    return {
        "n_windows": trial.suggest_int("n_windows", 3, 5),
        "F1": trial.suggest_categorical("F1", [8, 16, 24]),   # F2 = 2*F1 in {16,32,48}
        "kern": trial.suggest_categorical("kern", [32, 64, 96]),
        "eeg_dropout": trial.suggest_float("eeg_dropout", 0.1, 0.5),
        "tcn_depth": trial.suggest_int("tcn_depth", 1, 3),
        "tcn_kern": trial.suggest_categorical("tcn_kern", [3, 4, 5]),
        "tcn_dropout": trial.suggest_float("tcn_dropout", 0.1, 0.5),
        "trm_layers": trial.suggest_int("trm_layers", 1, 3),
        "trm_heads": trial.suggest_categorical("trm_heads", [2, 4]),  # divides every F2
        "branch_dropout": trial.suggest_float("branch_dropout", 0.1, 0.5),
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
        "label_smoothing": trial.suggest_categorical("label_smoothing", [0.0, 0.1, 0.2]),
    }


ENTRY = dict(
    kind="torch", build=build, space=space,
    defaults=dict(n_windows=5, F1=16, D=2, kern=64, eeg_dropout=0.3,
                  tcn_depth=2, tcn_kern=4, tcn_dropout=0.3,
                  trm_layers=2, trm_heads=2, branch_dropout=0.3,
                  lr=1e-3, weight_decay=0.01, label_smoothing=0.1, aug=False,
                  epochs=500, batch_size=64, resample_to=1125, use_ea=False),
    datasets=["2a_ee"])
