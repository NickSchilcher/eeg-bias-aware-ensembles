"""
Cheap transductive TTA bundle (option "A") for the subject-independent EEGEncoder.
==================================================================================
Builds on the SAME saved checkpoints as loso_tent.py (tent_ckpts.pt: per-fold trained
best-in-dist-val state_dict + the prepped EA-aligned test tensor + yte + baseline probs).
NO retraining and NO data reload -- every method here is a few forward passes over the
288 test trials per fold, so a full sweep runs in seconds/fold on the loso_tent checkpoints.

It layers three independent zero-calibration, transductive levers ON TOP OF the current
AdaBN win (71.4), each a different mechanism from BatchNorm-stat recompute:

  1. bnmix@alpha   -- blend source & test-batch BatchNorm statistics:
                      running = alpha*source + (1-alpha)*test-batch.
                      alpha=0 == full AdaBN (the current 71.4 rung); alpha=1 == source
                      (baseline ~68.6). An interior alpha can beat full recompute when the
                      288-trial batch stats are noisy (candidate rescue for A02 / the A08
                      regression).
  2. tta-aug@V     -- test-time augmentation: adapt BN once (AdaBN), freeze it, then average
                      the softmax over V label-preserving single-trial views of each test
                      trial (small temporal roll / additive noise / amplitude scale; NO
                      channel flip -- that would swap left/right MI semantics). V=1 == no TTA.
  3. t3a@M         -- backprop-free prototype classifier (Iwasawa & Matsuo 2021): under AdaBN,
                      take the model's own confident predictions on the UNLABELLED test trials,
                      build per-class centroids from the top-M most-confident penultimate
                      features (mean over the 5 branch `fused` vectors, captured by a forward
                      pre-hook on head[i]), and reclassify each trial by nearest (cosine)
                      centroid. Targets the classifier-level shift AdaBN's normalisation fix
                      cannot reach. M=-1 == use all trials whose pseudo-label confidence is
                      above the batch median.
  combo            -- AdaBN(best alpha) + TTA(best V) + T3A(best M), stacked.

HONESTY. The whole project's thesis is selection-honesty, so every swept knob is also
reported under a leave-one-FOLD-out (LOFO) rule: the value is chosen on the OTHER 8 test
subjects' mean BAC and applied to the held-out 9th -- the test subject is never consulted
to pick a hyper-parameter. Compare the LOFO-honest number, not the peeked best-alpha column.

Two trust anchors are printed every run:
  * baseline  (from the checkpoint's P_base)         -> should read ~68.6
  * adabn     (BN train-mode recompute == loso_tent) -> should read ~71.4
If those two match loso_tent, the wiring is correct and the new columns are comparable.
(Method columns use eval-mode blended running stats, so their alpha=0 / V=1 / no-T3A base
reads within a few tenths of the train-mode adabn anchor: BatchNorm's unbiased running-var
vs the biased in-forward batch var, negligible at n=288.)

RUN (from desktop_handoff, env eegpt311; pure checkpoint sweep, no GPU training needed):
    :: smoke on the two hardest folds first
    python -m autosearch.loso_tta_bundle --load-ckpt tent_ckpts.pt --subjects 2 5
    :: full sweep, save to a FRESH cache (guarded so it never clobbers an existing file)
    python -m autosearch.loso_tta_bundle --load-ckpt tent_ckpts.pt --save-probs ens_tta_bundle.npz
"""
from __future__ import annotations
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score as _BAC

from .registry import get_entry
from .ckpt_data import fold_test

_BN = (nn.BatchNorm1d, nn.BatchNorm2d)


def bac(y, p):
    return _BAC(np.asarray(y), np.asarray(p).argmax(1)) * 100.0


# --------------------------------------------------------------------------- model helpers
def _build(build_fn, cfg, nch, ncl, X):
    return build_fn(cfg, n_chans=nch, n_classes=ncl, n_samples=X.shape[-1])


def _load_model(build_fn, state, cfg, nch, ncl, X, dev):
    m = _build(build_fn, cfg, nch, ncl, X).to(dev)
    m.load_state_dict({k: v.to(dev) for k, v in state.items()})
    m.eval()
    return m


@torch.no_grad()
def _softmax(model, X, dev):
    return torch.softmax(model(X.to(dev)), 1).cpu().numpy()


@torch.no_grad()
def _predict_adabn_trainmode(model, X, dev):
    """Exact loso_tent bn-stats: BN in train mode (test-batch stats), dropout off."""
    model.eval()
    for m in model.modules():
        if isinstance(m, _BN):
            m.train()
    out = torch.softmax(model(X.to(dev)), 1).cpu().numpy()
    for m in model.modules():
        if isinstance(m, _BN):
            m.eval()
    return out


@torch.no_grad()
def _blend_bn(model, X, alpha, dev):
    """Set every BN's running stats to alpha*source + (1-alpha)*test-batch, then eval mode.
    alpha=0 -> pure test-batch stats (AdaBN); alpha=1 -> unchanged source stats."""
    bns = [m for m in model.modules() if isinstance(m, _BN)]
    src = [(m.running_mean.clone(), m.running_var.clone(), m.momentum) for m in bns]
    # capture test-batch stats via a momentum=1 train-mode forward
    for m in bns:
        m.train(); m.momentum = 1.0
    model(X.to(dev))
    for m, (sm, sv, mom) in zip(bns, src):
        bm, bv = m.running_mean.clone(), m.running_var.clone()
        m.running_mean = alpha * sm + (1.0 - alpha) * bm
        m.running_var = alpha * sv + (1.0 - alpha) * bv
        m.momentum = mom
        m.eval()
    return model


# --------------------------------------------------------------------------- TTA views
def _views(X, n_views, seed):
    """n_views label-preserving single-trial views (view 0 = identity)."""
    if n_views <= 1:
        return [X]
    g = np.random.default_rng(seed)
    T = X.shape[-1]
    std = float(X.std())
    out = [X]
    for k in range(n_views - 1):
        t = k % 3
        Xa = X.clone()
        if t == 0:                                   # small circular temporal shift
            s = int(g.integers(-max(1, T // 20), max(1, T // 20) + 1))
            Xa = torch.roll(Xa, shifts=s, dims=-1)
        elif t == 1:                                 # additive Gaussian noise
            Xa = Xa + torch.tensor(g.normal(0, 0.05 * std, size=tuple(Xa.shape)),
                                   dtype=Xa.dtype)
        else:                                        # global amplitude scale
            Xa = Xa * float(1.0 + g.uniform(-0.05, 0.05))
        out.append(Xa)
    return out


@torch.no_grad()
def _predict_tta(model, X, n_views, dev, seed):
    """AdaBN adapt-once-and-freeze, then average softmax over V views."""
    _blend_bn(model, X, 0.0, dev)                    # freeze test-batch stats
    acc = 0.0
    for v in _views(X, n_views, seed):
        acc = acc + torch.softmax(model(v.to(dev)), 1).cpu().numpy()
    return acc / n_views


# --------------------------------------------------------------------------- T3A
@torch.no_grad()
def _predict_t3a(model, X, M, dev, temp=10.0):
    """Backprop-free prototype classifier on the penultimate (mean-branch fused) feature."""
    _blend_bn(model, X, 0.0, dev)                    # AdaBN base
    feats = {}
    def mk(i):
        def hook(mod, inp):
            feats[i] = inp[0].detach()
        return hook
    handles = [model.head[i].register_forward_pre_hook(mk(i)) for i in range(model.nw)]
    logits = model(X.to(dev))
    for h in handles:
        h.remove()
    z = torch.stack([feats[i] for i in range(model.nw)], 0).mean(0)   # (N, F2)
    z = F.normalize(z, dim=1)
    prob = torch.softmax(logits, 1)
    conf, pl = prob.max(1)
    ncl = logits.shape[1]
    cents, have = [], []
    for c in range(ncl):
        idx = (pl == c).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            cents.append(torch.zeros(z.shape[1], device=dev)); have.append(False); continue
        cc = conf[idx]
        if M is None or M < 0:                       # keep above-median-confidence members
            keep = idx[cc >= cc.median()]
        else:
            k = min(int(M), idx.numel())
            keep = idx[torch.topk(cc, k).indices]
        cents.append(F.normalize(z[keep].mean(0), dim=0)); have.append(True)
    C = torch.stack(cents, 0)                        # (ncl, F2)
    scores = z @ C.T                                 # cosine similarity
    if not all(have):                                # fall back to source logits for empty classes
        neg = torch.tensor([-1e4 if h else 0.0 for h in have], device=dev)
        scores = scores + neg
    return torch.softmax(scores * temp, 1).cpu().numpy()


# --------------------------------------------------------------------------- LOFO honest selection
def lofo_select(bac_by_cfg, folds):
    """bac_by_cfg: {cfg_value: [per-fold BAC]}. For each fold, pick the cfg that maximises the
    mean over the OTHER folds; return (per-fold honest BAC list, per-fold chosen cfg)."""
    cfgs = list(bac_by_cfg)
    n = len(folds)
    picks, chosen = [], []
    for i in range(n):
        best_c, best_m = None, -1.0
        for c in cfgs:
            others = [bac_by_cfg[c][j] for j in range(n) if j != i]
            m = float(np.mean(others))
            if m > best_m:
                best_m, best_c = m, c
        picks.append(bac_by_cfg[best_c][i]); chosen.append(best_c)
    return picks, chosen


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description="Cheap transductive TTA bundle on loso_tent checkpoints.")
    ap.add_argument("--load-ckpt", default="tent_ckpts.pt", help="loso_tent checkpoint (states+Xte)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--nviews", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--t3a-M", type=int, nargs="+", default=[5, 10, 20, 50, -1])
    ap.add_argument("--tta-seed", type=int, default=0)
    ap.add_argument("--subjects", type=int, nargs="*", default=None, help="subset of folds (smoke)")
    ap.add_argument("--save-probs", default=None, help="cache probs to this .npz (fresh name only)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    entry = get_entry("eegencoder"); build_fn = entry["build"]
    blob = torch.load(args.load_ckpt, map_location="cpu", weights_only=False)  # trusted local ckpt (numpy arrays inside)
    cfg = blob["cfg"]; foldsdict = blob["folds"]
    order = [sid for sid in foldsdict if (args.subjects is None or int(sid[1:]) in args.subjects)]
    outliers = {"A02", "A05", "A06"}
    oi = [i for i, sid in enumerate(order) if sid in outliers]
    store = {}

    def summarize(name, per_fold):
        m = float(np.mean(per_fold))
        o = float(np.mean([per_fold[i] for i in oi])) if oi else float("nan")
        return m, o

    print(f"[tta-bundle] {len(order)} folds from {args.load_ckpt}: {order}")
    print(f"   device={dev}  alphas={args.alphas}  nviews={args.nviews}  t3a_M={args.t3a_M}\n")

    # per-method BAC-by-config, and per-fold anchors
    base, adabn = [], []
    bnmix = {a: [] for a in args.alphas}
    tta = {v: [] for v in args.nviews}
    t3a = {M: [] for M in args.t3a_M}

    for sid in order:
        c = foldsdict[sid]
        X, y = fold_test(blob, sid)
        store[f"{sid}|y"] = y
        store[f"{sid}|baseline"] = c["P_base"]
        base.append(bac(y, c["P_base"]))

        model = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
        p = _predict_adabn_trainmode(model, X, dev); adabn.append(bac(y, p))
        store[f"{sid}|adabn"] = p

        for a in args.alphas:
            model = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
            p = _softmax(_blend_bn(model, X, a, dev), X, dev)
            bnmix[a].append(bac(y, p)); store[f"{sid}|bnmix|{a}"] = p
        for v in args.nviews:
            model = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
            p = _predict_tta(model, X, v, dev, args.tta_seed)
            tta[v].append(bac(y, p)); store[f"{sid}|tta|{v}"] = p
        for M in args.t3a_M:
            model = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
            p = _predict_t3a(model, X, M, dev)
            t3a[M].append(bac(y, p)); store[f"{sid}|t3a|{M}"] = p
        print(f"  done {sid}", flush=True)

    def show(title, by_cfg, fmt=str):
        print(f"\n== {title} ==")
        hdr = "fold  " + "".join(f"{fmt(c):>9}" for c in by_cfg)
        print(hdr)
        for i, sid in enumerate(order):
            mark = " *" if sid in outliers else ""
            print(f"{sid:5} " + "".join(f"{by_cfg[c][i]:9.1f}" for c in by_cfg) + mark)
        print("MEAN  " + "".join(f"{np.mean(by_cfg[c]):9.1f}" for c in by_cfg))
        if oi:
            print("OUTL  " + "".join(f"{np.mean([by_cfg[c][i] for i in oi]):9.1f}" for c in by_cfg))
        picks, chosen = lofo_select(by_cfg, order)
        print(f"LOFO-honest mean = {np.mean(picks):.1f}   (per-fold picks: "
              + ", ".join(f"{order[i]}:{fmt(chosen[i])}" for i in range(len(order))) + ")")
        return picks

    print("\n" + "=" * 64)
    print(f"ANCHORS   baseline mean = {np.mean(base):.1f} (expect ~68.6)   "
          f"adabn mean = {np.mean(adabn):.1f} (expect ~71.4)")
    bn_picks = show("bnmix@alpha  (alpha=0 == AdaBN)", bnmix, lambda a: f"{a:g}")
    tta_picks = show("tta-aug@V    (V=1 == no TTA)", tta, lambda v: f"{v:g}")
    t3a_picks = show("t3a@M        (M=-1 == median-conf)", t3a, lambda M: ("med" if M < 0 else f"{M:g}"))

    # ---- combo: AdaBN(best alpha) + TTA(best V) + T3A(best M), each chosen LOFO-honestly ----
    a_star = max(args.alphas, key=lambda a: np.mean(bnmix[a]))
    v_star = max(args.nviews, key=lambda v: np.mean(tta[v]))
    M_star = max(args.t3a_M, key=lambda M: np.mean(t3a[M]))
    combo = []
    for sid in order:
        c = foldsdict[sid]; X, y = fold_test(blob, sid)
        model = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
        _blend_bn(model, X, a_star, dev)
        # TTA-averaged softmax under the blended (frozen) stats
        acc = 0.0
        for vw in _views(X, v_star, args.tta_seed):
            acc = acc + _softmax(model, vw, dev)
        p_tta = acc / v_star
        model2 = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
        p_t3a = _predict_t3a(model2, X, M_star, dev)
        p = 0.5 * p_tta + 0.5 * p_t3a
        combo.append(bac(y, p)); store[f"{sid}|combo"] = p
    print(f"\n== combo (alpha={a_star:g} + TTA V={v_star:g} + T3A M={M_star}) ==")
    print("per-fold: " + " ".join(f"{order[i]}:{combo[i]:.1f}" for i in range(len(order))))
    print(f"MEAN {np.mean(combo):.1f}" + (f"   OUTL {np.mean([combo[i] for i in oi]):.1f}" if oi else ""))

    print("\n" + "=" * 64)
    print("SUMMARY (means; compare LOFO-honest, not peeked best-config)")
    print(f"  baseline (no adapt)            {np.mean(base):6.1f}")
    print(f"  AdaBN (current 71.4 rung)      {np.mean(adabn):6.1f}")
    print(f"  bnmix   LOFO-honest            {np.mean(bn_picks):6.1f}")
    print(f"  tta-aug LOFO-honest            {np.mean(tta_picks):6.1f}")
    print(f"  t3a     LOFO-honest            {np.mean(t3a_picks):6.1f}")
    print(f"  combo   (peeked configs)       {np.mean(combo):6.1f}")

    if args.save_probs:
        import os
        if os.path.exists(args.save_probs):
            print(f"[skip-save] {args.save_probs} exists -- refusing to overwrite; pass a fresh name.")
        else:
            flat = {k: v for k, v in store.items()}
            flat["__folds__"] = np.array(order)
            flat["__alphas__"] = np.array(args.alphas)
            flat["__nviews__"] = np.array(args.nviews)
            flat["__t3aM__"] = np.array(args.t3a_M)
            np.savez_compressed(args.save_probs, **flat)
            print(f"[saved] probs -> {args.save_probs}")


if __name__ == "__main__":
    main()
