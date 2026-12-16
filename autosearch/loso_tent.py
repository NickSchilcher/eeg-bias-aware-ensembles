"""
Test-Time Adaptation (TENT) for subject-independent EEGEncoder.
================================================================
Motivation (diagnose_subjects.py): the cross-subject gap is driven by GEOMETRIC OUTLIER
subjects (corr(outlierness, transfer) = -0.573; A02/A05/A06 are the far-out, low-accuracy
folds). EA/RA recenter only the MEAN covariance and cannot pull an outlier subject's whole
DISTRIBUTION in. Test-time adaptation attacks exactly that: at inference, adapt the trained
model to the held-out subject's own (UNLABELED) trials — zero-calibration preserved.

METHOD (Tent, Wang et al. 2021): freeze all weights except BatchNorm affine (gamma/beta),
put BatchNorm in train mode so it uses the TEST batch's statistics (dropout stays off), and
take a few gradient steps minimizing the mean prediction ENTROPY on the test trials. No labels
are used, so it stays zero-calibration. EEGEncoder's conv frontend + TCN are full of BatchNorm,
so this is a natural fit.

Reported per fold, as an ablation (each is honest — the test labels are never used):
  * baseline  = trained model, eval mode, running stats (= loso8 in-dist-early-stop, ~68.9).
  * bn-stats  = BatchNorm recomputed on the test batch, NO gradient steps (parameter-free,
                often most of the gain). This is the "BN adaptation" baseline for TENT.
  * tent@S    = bn-stats + S entropy-minimization steps on BN affine params.
Watch the OUTLIER folds (A02/A05/A06): TTA should help them most if the diagnosis is right.

TRAIN ONCE, ADAPT CHEAPLY: --save-ckpt writes each fold's best-in-dist-val state_dict, so a
TENT hyperparameter sweep (--tent-steps / --tent-lr) reruns with --load-ckpt in seconds/fold,
no retraining. Training mirrors ensemble_honest._train_member_honest EXACTLY (same seed, aug,
optimizer, schedule) on the loso8 all-8-subject split, so the baseline reproduces loso8.

RUN (from desktop_handoff, env eegpt311):
    :: train once (all-8 split, EA) + save checkpoints, and evaluate a first TENT setting
    python -m autosearch.loso_tent --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 7 \
        --tent-steps 0 1 5 10 --tent-lr 1e-3 --save-ckpt tent_ckpts.pt --save-probs ens_tent.npz
    :: sweep TENT cheaply from the saved checkpoints (no GPU training):
    python -m autosearch.loso_tent --load-ckpt tent_ckpts.pt --ea --tent-steps 0 1 3 5 10 20 --tent-lr 1e-3
    :: quick smoke on the two hardest folds:
    python -m autosearch.loso_tent --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 7 \
        --tent-steps 0 5 --subjects 2 5 --save-ckpt tent_ckpts_sm.pt
"""
from __future__ import annotations
import argparse, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score as _BAC

from . import datamod
from . import loso8_eegencoder as _l8          # registers the 2a_ee_loso8[_ea] keys at import
from .engine import sr_augment
from .registry import get_entry
from .ensemble_honest import _load_cfg
from .ckpt_data import rebuild_test

_BN = (nn.BatchNorm1d, nn.BatchNorm2d)


def bac(y, p):
    return _BAC(np.asarray(y), np.asarray(p).argmax(1)) * 100


# --------------------------------------------------------------------------- training
def _prep_fn(rs):
    def prep(X):
        t = torch.tensor(np.asarray(X), dtype=torch.float32)
        if rs and t.shape[-1] != rs:
            t = F.interpolate(t, size=rs, mode="linear", align_corners=False)
        return t
    return prep


def train_fold(entry, dataset, subject, cfg, seed, epochs):
    """Train EEGEncoder on one fold; return best-in-dist-val state_dict (CPU), the prepped
    test tensor, yte, and the baseline (best-val-epoch) test softmax. Recipe is byte-identical
    to ensemble_honest._train_member_honest (so the baseline reproduces loso8), except we KEEP
    the best-val model weights for adaptation instead of discarding the model."""
    import random, os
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
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0))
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
            loss = F.cross_entropy(model(Xe[idx].to(dev)), ye[idx].to(dev), label_smoothing=ls)
            opt.zero_grad(); loss.backward(); opt.step()
        v = _BAC(yval.numpy(), softmax_on(Xval).argmax(1))
        if v > best_val:                                    # honest in-distribution early stop
            best_val = v
            P_base = softmax_on(Xte)
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_state, Xte, yte.numpy(), P_base, cfg, d["n_chans"], d["n_classes"]


# --------------------------------------------------------------------------- TENT
def _configure_tent(model):
    """Freeze everything except BatchNorm affine; BN -> train mode (use test-batch stats),
    dropout stays OFF (model.eval() first). Returns the list of adaptable params."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for m in model.modules():
        if isinstance(m, _BN):
            m.train()
            if m.weight is not None:
                m.weight.requires_grad_(True); params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True); params.append(m.bias)
    return params


def tent_predict(build_model, best_state, cfg, n_chans, n_classes, Xte, steps, lr, dev):
    """Rebuild the trained model, TENT-adapt on the UNLABELED test trials, return softmax.
    steps=0 => BN-stats-only (parameter-free). Model is rebuilt fresh per call, so no leakage."""
    model = build_model(cfg, n_chans=n_chans, n_classes=n_classes, n_samples=Xte.shape[-1]).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    params = _configure_tent(model)
    X = Xte.to(dev)
    if steps > 0:
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(steps):
            p = torch.softmax(model(X), 1)
            ent = -(p * torch.log(p + 1e-8)).sum(1).mean()      # entropy to minimize
            opt.zero_grad(); ent.backward(); opt.step()
    with torch.no_grad():
        probs = torch.softmax(model(X), 1).cpu().numpy()         # BN train mode -> test-batch stats
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description="TENT test-time adaptation for subject-independent EEGEncoder.")
    ap.add_argument("--ea", action="store_true", help="use EA (2a_ee_loso8_ea); else 2a_ee_loso8")
    ap.add_argument("--trial", type=int, default=40)
    ap.add_argument("--study", default="peek_aug")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--aug-mult", type=float, default=1.0)
    ap.add_argument("--tent-steps", type=int, nargs="+", default=[0, 1, 5, 10])
    ap.add_argument("--tent-lr", type=float, default=1e-3)
    ap.add_argument("--subjects", type=int, nargs="*", default=None, help="subset of folds (smoke)")
    ap.add_argument("--save-ckpt", default=None, help="save per-fold trained states here")
    ap.add_argument("--load-ckpt", default=None, help="load states (skip training) and only run TENT")
    ap.add_argument("--save-probs", default=None, help="cache baseline + tent softmax to this .npz")
    args = ap.parse_args()

    dataset = "2a_ee_loso8_ea" if args.ea else "2a_ee_loso8"
    entry = get_entry("eegencoder"); build_model = entry["build"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    folds = [(s, f"A{s:02d}") for s in (args.subjects or range(1, 10))]
    outliers = {"A02", "A05", "A06"}

    # ---- obtain per-fold trained states + baseline probs (train or load) ----
    ck = {}
    if args.load_ckpt:
        blob = torch.load(args.load_ckpt, map_location="cpu", weights_only=False)
        cfg = blob["cfg"]
        for s, sid in folds:
            if sid not in blob["folds"]:
                raise SystemExit(f"{sid} not in checkpoint {args.load_ckpt}")
            ck[sid] = blob["folds"][sid]
        print(f"[load-ckpt] {list(ck)} from {args.load_ckpt}")
    else:
        cfg, src = _load_cfg("eegencoder", "2a_ee", args.study, args.trial)
        cfg["batch_size"] = args.batch_size; cfg["aug_mult"] = args.aug_mult; cfg["aug"] = args.aug_mult > 0
        print(f"[loso_tent] train dataset={dataset} cfg={src} "
              f"(batch={cfg['batch_size']}, aug_mult={cfg['aug_mult']}, epochs={args.epochs}, seed={args.seed})")
        t0 = time.time()
        for s, sid in folds:
            st, Xte, yte, P_base, cfg_used, nch, ncl = train_fold(entry, dataset, s, cfg, args.seed, args.epochs)
            ck[sid] = {"state": st, "Xte": Xte, "yte": yte, "P_base": P_base, "nch": nch, "ncl": ncl}
            cfg = cfg_used
            print(f"  trained {sid}  baseline={bac(yte,P_base):.1f}  ({time.time()-t0:.0f}s)", flush=True)
        if args.save_ckpt:
            torch.save({"cfg": cfg, "folds": ck}, args.save_ckpt)
            print(f"[saved] checkpoints -> {args.save_ckpt}")

    # ---- TENT sweep (cheap; rebuild + adapt per fold per step-count) ----
    cols = ["baseline"] + [("bn-stats" if s == 0 else f"tent@{s}") for s in args.tent_steps]
    print("\n" + f"{'fold':6}" + "".join(f"{c:>10}" for c in cols))
    table = {c: [] for c in cols}
    store = {"folds": [sid for _, sid in folds], "steps": args.tent_steps}
    for s, sid in folds:
        c = ck[sid]
        Xte, yte = (c["Xte"], c["yte"]) if "Xte" in c else rebuild_test(dataset, cfg, sid)
        row = [bac(yte, c["P_base"])]; store[f"{sid}|y"] = yte; store[f"{sid}|baseline"] = c["P_base"]
        for st in args.tent_steps:
            probs = tent_predict(build_model, c["state"], cfg, c["nch"], c["ncl"], Xte, st, args.tent_lr, dev)
            row.append(bac(yte, probs)); store[f"{sid}|tent{st}"] = probs
        mark = " *" if sid in outliers else ""
        print(f"{sid:6}" + "".join(f"{v:10.1f}" for v in row) + mark)
        for cname, v in zip(cols, row):
            table[cname].append(v)
    print(f"{'MEAN':6}" + "".join(f"{np.mean(table[c]):10.1f}" for c in cols))
    print(f"{'  (* = geometric-outlier folds A02/A05/A06)'}")
    # outlier-only means (the folds TTA is meant to help)
    oi = [i for i, (_, sid) in enumerate(folds) if sid in outliers]
    if oi:
        print(f"{'OUTL':6}" + "".join(f"{np.mean([table[c][i] for i in oi]):10.1f}" for c in cols))

    if args.save_probs:
        np.savez_compressed(args.save_probs, **{k: v for k, v in store.items() if not isinstance(v, list)},
                            __folds__=np.array(store["folds"]), __steps__=np.array(store["steps"]))
        print(f"[saved] probs -> {args.save_probs}")


def _reload_test(dataset, subject, cfg):
    """Re-derive the prepped test tensor for a fold (used when adapting from a loaded ckpt)."""
    prep = _prep_fn(cfg.get("resample_to", None))
    d = datamod.get_subject(dataset, subject, use_ea=bool(cfg.get("use_ea", False)),
                            val_strategy=cfg.get("val_strategy"))
    return prep(d["Xte"])


if __name__ == "__main__":
    main()
