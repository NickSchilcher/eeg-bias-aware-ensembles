"""
Standalone SAM (Sharpness-Aware Minimisation; Foret et al. 2021) wrapper.
========================================================================
Extracted so that BOTH the cross-subject trainer (`loso_sam.py`) and the
within-subject trainers (`engine.run_torch`, `ensemble_honest._train_member_honest`)
can share ONE implementation.

WHY A SEPARATE MODULE: `loso_sam.py` imports `from .engine import sr_augment` and
`from .ensemble_honest import _load_cfg`. Importing SAM *from* `loso_sam` into either
of those would therefore be a circular import. This module deliberately imports
NOTHING from the package -- torch only -- so anything may import it safely.

`loso_sam.py` is left UNTOUCHED (it keeps its own copy of this class), so every
cross-subject number in HANDOFF_v12 stays reproducible from the exact code that
produced it. The implementation below is a verbatim copy of that class. **If you
change one, change both.**

CANONICAL PER-BATCH ORDERING -- copy this exactly (from `loso_sam.train_fold`);
getting the BN ordering wrong inflates results silently:

    enable_bn_running(model)
    loss = F.cross_entropy(model(xb), yb, label_smoothing=ls)
    base.zero_grad(); loss.backward(); sam.first_step()

    disable_bn_running(model)      # do NOT let the perturbed pass update BN running stats
    base.zero_grad()
    F.cross_entropy(model(xb), yb, label_smoothing=ls).backward()
    sam.second_step()
    enable_bn_running(model)

Cost: two forward/backward passes per batch, i.e. ~2x training time.
"""
from __future__ import annotations

import torch
import torch.nn as nn

_BN = (nn.BatchNorm1d, nn.BatchNorm2d)


class SAM:
    """Minimal SAM over a base optimizer (davda54-style two-step ascent/descent)."""

    def __init__(self, params, base_opt, rho=0.05):
        self.params = [p for p in params if p.requires_grad]
        self.base = base_opt
        self.rho = rho
        self._e = {}

    @torch.no_grad()
    def first_step(self):
        g = [p.grad for p in self.params if p.grad is not None]
        norm = torch.norm(torch.stack([gi.norm(2) for gi in g]), 2) + 1e-12
        scale = self.rho / norm
        for p in self.params:
            if p.grad is None:
                continue
            e = p.grad * scale
            p.add_(e)
            self._e[p] = e

    @torch.no_grad()
    def second_step(self):
        for p in self.params:
            if p in self._e:
                p.sub_(self._e[p])
        self.base.step()
        self._e = {}


def disable_bn_running(model):
    """Freeze BatchNorm running-stat updates (used for SAM's perturbed second forward)."""
    for m in model.modules():
        if isinstance(m, _BN):
            m._sam_mom = m.momentum
            m.momentum = 0.0


def enable_bn_running(model):
    """Restore BatchNorm momentum saved by `disable_bn_running`."""
    for m in model.modules():
        if isinstance(m, _BN) and hasattr(m, "_sam_mom"):
            m.momentum = m._sam_mom


def sam_batch_step(model, sam, base_opt, loss_fn):
    """One SAM batch update, with the canonical BN ordering above.

    `loss_fn()` must recompute the forward pass and return a scalar loss; it is
    called TWICE (unperturbed, then perturbed).
    """
    enable_bn_running(model)
    loss = loss_fn()
    base_opt.zero_grad()
    loss.backward()
    sam.first_step()

    disable_bn_running(model)
    base_opt.zero_grad()
    loss_fn().backward()
    sam.second_step()
    enable_bn_running(model)
    return loss
