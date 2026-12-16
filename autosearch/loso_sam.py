"""
SAM (Sharpness-Aware Minimization) source training for the subject-independent EEGEncoder.
=========================================================================================
Structural lever, complementary to the test-time adaptations. Plain ERM on the 8 pooled source
subjects lets EEGEncoder lean on subject-specific features (strict-inductive floor ~64%). SAM
(Foret et al. 2021) instead minimises the loss over a rho-ball in weight space -> flatter minima,
which generalise across subjects. It should lift BOTH the strict-inductive number AND the
transductive stack (EA / AdaBN / T3A / SHOT all apply unchanged on top of a flatter backbone).

This is deliberately a DROP-IN: the training recipe is byte-identical to loso_tent.train_fold
(same all-8 loso8 split, seed, S&R augmentation, epochs, best-in-distribution-val selection) --
the ONLY change is Adam -> SAM(Adam). Checkpoints are written in the SAME blob format as
loso_tent (--save-ckpt), so the existing analysers consume them with no changes:
    python -m autosearch.loso_tta_bundle --load-ckpt tent_ckpts_sam.pt   # AdaBN / T3A / bnmix / tta
    python -m autosearch.loso_shot       --load-ckpt tent_ckpts_sam.pt   # SHOT (+T3A)
The prints here give per-fold baseline (best-in-dist-val test BAC); the transductive rungs come
from those two analysers, so SAM's effect is read as their mean vs the ERM checkpoints' mean.

rho is fixed at 0.05 (SAM's robust default) and NOT selected on any test subject -> honesty-clean.
SAM does two forward/backwards per batch (~2x train time: fast-config fold ~12min -> ~24min,
~3.5h for 9 folds); BatchNorm running stats are frozen on the second (perturbed) forward.

RUN (from desktop_handoff, env eegpt311; GPU training; FRESH ckpt name so nothing is clobbered):
    python -m autosearch.loso_sam --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 7 \
        --rho 0.05 --save-ckpt tent_ckpts_sam.pt
    :: smoke on two folds first:
    python -m autosearch.loso_sam --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 7 \
        --subjects 2 5 --save-ckpt tent_ckpts_sam_sm.pt
    :: seed 11 for the multi-seed confirmation, later:
    python -m autosearch.loso_sam --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 11 \
        --rho 0.05 --save-ckpt tent_ckpts_sam_s11.pt
"""
from __future__ import annotations
import argparse, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

from . import datamod
from . import loso8_eegencoder as _l8              # registers 2a_ee_loso8[_ea] at import
from .engine import sr_augment
from .registry import get_entry
from .ensemble_honest import _load_cfg
from sklearn.metrics import balanced_accuracy_score as _BAC
from .loso_tent import _prep_fn, bac, _BN


# --------------------------------------------------------------------------- SAM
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


def _disable_bn_running(model):
    for m in model.modules():
        if isinstance(m, _BN):
            m._sam_mom = m.momentum
            m.momentum = 0.0


def _enable_bn_running(model):
    for m in model.modules():
        if isinstance(m, _BN) and hasattr(m, "_sam_mom"):
            m.momentum = m._sam_mom


# --------------------------------------------------------------------------- training (recipe == loso_tent, opt = SAM)
def train_fold_sam(entry, dataset, subject, cfg, seed, epochs, rho):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); os.environ["PYTHONHASHSEED"] = str(seed)

    cfg = dict(cfg); cfg["epochs"] = epochs
    dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    prep = _prep_fn(cfg.get("resample_to", None))
    d = datamod.get_subject(dataset, subject, use_ea=bool(cfg.get("use_ea", False)),
                            val_strategy=cfg.get("val_strategy"))
    Xtr = prep(d["Xtr"]); ytr = torch.tensor(d["ytr"]).long()
    Xval = prep(d["Xval"]); yval = torch.tensor(d["yval"]).long()
    Xte = prep(d["Xte"]); yte = torch.tensor(d["yte"]).long()

    model = entry["build"](cfg, n_chans=d["n_chans"], n_classes=d["n_classes"],
                           n_samples=Xtr.shape[-1]).to(dev)
    base = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0))
    sam = SAM(model.parameters(), base, rho=rho)
    bs = cfg.get("batch_size", 64); ls = cfg.get("label_smoothing", 0.0)
    use_aug = cfg.get("aug", False); aug_mult = cfg.get("aug_mult", 1.0)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def softmax_on(X):
        model.eval()
        out = [torch.softmax(model(X[i:i+256].to(dev)), 1).cpu() for i in range(0, len(X), 256)]
        return torch.cat(out, 0).numpy()

    best_val, P_base, best_state = -1.0, None, None
    for ep in range(epochs):
        if use_aug:
            xa, ya = sr_augment(Xtr.numpy(), ytr.numpy(), rng, multiplier=aug_mult)
            Xe = torch.cat([Xtr, torch.tensor(xa, dtype=torch.float32)], 0)
            ye = torch.cat([ytr, torch.tensor(ya).long()], 0)
        else:
            Xe, ye = Xtr, ytr
        perm = torch.randperm(len(Xe)); model.train()
        for i in range(0, len(Xe), bs):
            idx = perm[i:i+bs]
            xb = Xe[idx].to(dev); yb = ye[idx].to(dev)
            # --- SAM step 1: ascend to worst-case weights in the rho-ball (BN stats update here) ---
            _enable_bn_running(model)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=ls)
            base.zero_grad(); loss.backward(); sam.first_step()
            # --- SAM step 2: gradient at perturbed weights, applied by the base optimizer ---
            _disable_bn_running(model)                    # do not double-update running stats
            base.zero_grad()
            F.cross_entropy(model(xb), yb, label_smoothing=ls).backward()
            sam.second_step()
            _enable_bn_running(model)
        vb = _BAC(yval.numpy(), softmax_on(Xval).argmax(1))   # honest in-distribution early stop (balanced)
        if vb > best_val:
            best_val = vb
            P_base = softmax_on(Xte)
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    del model, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_state, Xte, yte.numpy(), P_base, cfg, d["n_chans"], d["n_classes"]


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description="SAM source training for subject-independent EEGEncoder.")
    ap.add_argument("--ea", action="store_true", help="use EA (2a_ee_loso8_ea); else 2a_ee_loso8")
    ap.add_argument("--trial", type=int, default=40)
    ap.add_argument("--study", default="peek_aug")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--aug-mult", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--save-ckpt", default="tent_ckpts_sam.pt")
    args = ap.parse_args()

    if args.save_ckpt and os.path.exists(args.save_ckpt):
        raise SystemExit(f"[abort] {args.save_ckpt} exists -- pass a fresh --save-ckpt name.")

    dataset = "2a_ee_loso8_ea" if args.ea else "2a_ee_loso8"
    entry = get_entry("eegencoder")
    cfg, src = _load_cfg("eegencoder", "2a_ee", args.study, args.trial)
    cfg["batch_size"] = args.batch_size; cfg["aug_mult"] = args.aug_mult; cfg["aug"] = args.aug_mult > 0

    folds = [(s, f"A{s:02d}") for s in (args.subjects or range(1, 10))]
    print(f"[loso_sam] SAM(rho={args.rho}) dataset={dataset} cfg={src} "
          f"(batch={cfg['batch_size']}, aug_mult={cfg['aug_mult']}, epochs={args.epochs}, seed={args.seed})")
    ck = {}; t0 = time.time()
    for s, sid in folds:
        st, Xte, yte, P_base, cfg_used, nch, ncl = train_fold_sam(
            entry, dataset, s, cfg, args.seed, args.epochs, args.rho)
        ck[sid] = {"state": st, "Xte": Xte, "yte": yte, "P_base": P_base, "nch": nch, "ncl": ncl}
        cfg = cfg_used
        print(f"  trained {sid}  baseline={bac(yte, P_base):.1f}  ({time.time()-t0:.0f}s)", flush=True)
        if args.save_ckpt:                              # checkpoint after every fold (resumable-ish)
            torch.save({"cfg": cfg, "folds": ck}, args.save_ckpt)
    base_mean = np.mean([bac(ck[sid]["yte"], ck[sid]["P_base"]) for _, sid in folds])
    print(f"\n[loso_sam] baseline (best-in-dist-val) mean = {base_mean:.1f}  "
          f"(ERM ref ~68.6; run the two analysers on {args.save_ckpt} for AdaBN/T3A/SHOT)")
    if args.save_ckpt:
        print(f"[saved] SAM checkpoints -> {args.save_ckpt}")


if __name__ == "__main__":
    main()
