"""
SHOT (Source HypOthesis Transfer) test-time adaptation for the subject-independent EEGEncoder.
=============================================================================================
The successor to the Tent/T3A line: Tent adapted only BN affine (no gain here), T3A adapted the
CLASSIFIER (+1.1). SHOT (Liang et al. 2020) adapts the FEATURE ENCODER while FREEZING the
classifier head, using two label-free objectives on the held-out subject's UNLABELLED trials:
  * information maximisation (IM): minimise per-trial prediction entropy AND maximise the
    entropy of the batch-mean prediction (keep all 4 classes used) -> confident + diverse;
  * self-supervised pseudo-labels: nearest-centroid pseudo-labels on the penultimate feature
    (SHOT's DeepCluster-style scheme, one refinement), used as a cross-entropy target.
Zero-calibration is preserved (no test labels ever touched). Runs on the SAME loso_tent
checkpoints as loso_tta_bundle -- NO retraining. BN stays in train mode (test-batch stats, i.e.
AdaBN) throughout, dropout off; only the encoder (everything except head[i]) is updated.

steps=0 == pure AdaBN (the 71.4 rung), so it is a built-in anchor: if SHOT ever hurts, the honest
leave-one-subject-out step selection falls back to 0 and there is no regression. Every knob
(#steps, lr, pseudo-label weight) is swept and the reported number uses LOFO honest selection.

Reference columns printed every run: baseline (~68.6), adabn (~71.4), t3a@50 (~72.6 s7 / 72.8 savg)
-- so you can see immediately whether SHOT, or SHOT+T3A, beats the current 72.8 best.

RUN (from desktop_handoff, env eegpt311; checkpoint sweep, light GPU, no training):
    :: smoke on the two hardest folds
    python -m autosearch.loso_shot --load-ckpt tent_ckpts.pt --subjects 2 5
    :: full sweep, fresh cache (refuses to overwrite)
    python -m autosearch.loso_shot --load-ckpt tent_ckpts.pt --save-probs ens_shot.npz
    :: later: SHOT on the SAM-trained backbone
    python -m autosearch.loso_shot --load-ckpt tent_ckpts_sam.pt --save-probs ens_shot_sam.npz
"""
from __future__ import annotations
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import get_entry
from .ckpt_data import fold_test
from .loso_tta_bundle import (_BN, bac, _load_model, _predict_adabn_trainmode,
                              _predict_t3a, lofo_select)


# --------------------------------------------------------------------------- SHOT internals
def _feat_hooks(model):
    feats = {}
    def mk(i):
        def hook(m, inp): feats[i] = inp[0]
        return hook
    handles = [model.head[i].register_forward_pre_hook(mk(i)) for i in range(model.nw)]
    return feats, handles


def _forward_zlogits(model, X):
    """Return (z, logits): z = mean over branch `fused` features (penultimate), logits = model out."""
    feats, handles = _feat_hooks(model)
    logits = model(X)
    for h in handles:
        h.remove()
    z = torch.stack([feats[i] for i in range(model.nw)], 0).mean(0)
    return z, logits


@torch.no_grad()
def _shot_pseudo(z, logits, ncl):
    """SHOT self-supervised pseudo-labels: prob-weighted centroids, nearest-centroid, one refine."""
    p = torch.softmax(logits, 1)
    zn = F.normalize(z, dim=1)
    C = (p.t() @ zn) / (p.sum(0, keepdim=True).t() + 1e-8)     # (ncl, F)
    C = F.normalize(C, dim=1)
    pl = (zn @ C.t()).argmax(1)
    oh = F.one_hot(pl, ncl).float()
    C = (oh.t() @ zn) / (oh.sum(0, keepdim=True).t() + 1e-8)
    C = F.normalize(C, dim=1)
    return (zn @ C.t()).argmax(1)


def _configure_shot(model):
    """BN -> train mode (test-batch stats), dropout off, freeze the classifier heads, adapt the rest."""
    model.eval()
    for m in model.modules():
        if isinstance(m, _BN):
            m.train()
    enc_params = []
    for name, p in model.named_parameters():
        is_head = name.startswith("head.")            # per-branch nn.Linear classifiers
        p.requires_grad_(not is_head)
        if not is_head:
            enc_params.append(p)
    return enc_params


def shot_predict(build_fn, state, cfg, nch, ncl, X, steps, lr, beta, dev, bs=128):
    """AdaBN base, then `steps` epochs of SHOT encoder adaptation; return test softmax.
    steps=0 -> pure AdaBN (no adaptation). Model rebuilt fresh, so no cross-fold leakage."""
    model = _load_model(build_fn, state, cfg, nch, ncl, X, dev)
    if steps <= 0:
        return _predict_adabn_trainmode(model, X, dev)
    enc = _configure_shot(model)
    opt = torch.optim.Adam(enc, lr=lr)
    Xd = X.to(dev)
    n = Xd.shape[0]
    for _ in range(steps):
        with torch.no_grad():                          # refresh pseudo-labels each epoch (SHOT)
            z, lg = _forward_zlogits(model, Xd)
            pl = _shot_pseudo(z, lg, ncl)
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = Xd[idx]
            _, logits = _forward_zlogits(model, xb)
            p = torch.softmax(logits, 1)
            ent = -(p * torch.log(p + 1e-8)).sum(1).mean()          # minimise per-trial entropy
            mp = p.mean(0)
            gent = -(mp * torch.log(mp + 1e-8)).sum()               # maximise batch-mean entropy
            im = ent - gent
            ce = F.cross_entropy(logits, pl[idx])
            loss = im + beta * ce
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        probs = torch.softmax(model(Xd), 1).cpu().numpy()           # BN train mode -> test-batch stats
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs


# --------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description="SHOT source-free encoder adaptation on loso_tent checkpoints.")
    ap.add_argument("--load-ckpt", default="tent_ckpts.pt")
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 1, 3, 10],
                    help="SHOT adaptation epochs to sweep (0 == pure AdaBN)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.3, help="pseudo-label CE weight")
    ap.add_argument("--t3a-M", type=int, default=50, help="M for the T3A reference / SHOT+T3A combo")
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--save-probs", default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    build_fn = get_entry("eegencoder")["build"]
    blob = torch.load(args.load_ckpt, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]; fd = blob["folds"]
    order = [sid for sid in fd if (args.subjects is None or int(sid[1:]) in args.subjects)]
    outliers = {"A02", "A05", "A06"}
    oi = [i for i, sid in enumerate(order) if sid in outliers]
    store = {}

    base, adabn, t3a = [], [], []
    shot = {s: [] for s in args.steps}
    shot_t3a = {s: [] for s in args.steps}

    print(f"[shot] {len(order)} folds from {args.load_ckpt}: {order}")
    print(f"   dev={dev}  steps={args.steps}  lr={args.lr}  beta={args.beta}  t3aM={args.t3a_M}\n")

    for sid in order:
        c = fd[sid]; X, y = fold_test(blob, sid)
        store[f"{sid}|y"] = y; store[f"{sid}|baseline"] = c["P_base"]
        base.append(bac(y, c["P_base"]))

        m = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
        p_ada = _predict_adabn_trainmode(m, X, dev); adabn.append(bac(y, p_ada))
        m = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
        p_t3a = _predict_t3a(m, X, args.t3a_M, dev); t3a.append(bac(y, p_t3a))
        store[f"{sid}|adabn"] = p_ada; store[f"{sid}|t3a"] = p_t3a

        for s in args.steps:
            p = shot_predict(build_fn, c["state"], cfg, c["nch"], c["ncl"], X,
                             s, args.lr, args.beta, dev)
            shot[s].append(bac(y, p)); store[f"{sid}|shot|{s}"] = p
            p2 = 0.5 * p + 0.5 * p_t3a                              # SHOT + T3A ensemble
            shot_t3a[s].append(bac(y, p2)); store[f"{sid}|shot_t3a|{s}"] = p2
        print(f"  done {sid}", flush=True)

    def block(title, by):
        print(f"\n== {title} ==")
        print("fold  " + "".join(f"{('s'+str(s)):>9}" for s in by))
        for i, sid in enumerate(order):
            mark = " *" if sid in outliers else ""
            print(f"{sid:5} " + "".join(f"{by[s][i]:9.1f}" for s in by) + mark)
        print("MEAN  " + "".join(f"{np.mean(by[s]):9.1f}" for s in by))
        if oi:
            print("OUTL  " + "".join(f"{np.mean([by[s][i] for i in oi]):9.1f}" for s in by))
        picks, chosen = lofo_select(by, order)
        print(f"LOFO-honest mean = {np.mean(picks):.1f}  (picks: "
              + ", ".join(f"{order[i]}:{chosen[i]}" for i in range(len(order))) + ")")
        return np.mean(picks)

    print("\n" + "=" * 60)
    print(f"ANCHORS  baseline={np.mean(base):.1f} (exp ~68.6)  adabn={np.mean(adabn):.1f} (exp ~71.4)  "
          f"t3a@{args.t3a_M}={np.mean(t3a):.1f} (best-so-far 72.6/72.8)")
    shot_h = block("SHOT (encoder adapt; s0 == AdaBN)", shot)
    shot_t3a_h = block("SHOT + T3A ensemble", shot_t3a)

    print("\n" + "=" * 60)
    print("SUMMARY (means; compare LOFO-honest to the 72.8 best)")
    print(f"  baseline               {np.mean(base):6.1f}")
    print(f"  AdaBN                  {np.mean(adabn):6.1f}")
    print(f"  T3A@{args.t3a_M:<3d}              {np.mean(t3a):6.1f}")
    print(f"  SHOT      LOFO-honest  {shot_h:6.1f}")
    print(f"  SHOT+T3A  LOFO-honest  {shot_t3a_h:6.1f}")

    if args.save_probs:
        import os
        if os.path.exists(args.save_probs):
            print(f"[skip-save] {args.save_probs} exists -- pass a fresh name.")
        else:
            store["__folds__"] = np.array(order); store["__steps__"] = np.array(args.steps)
            np.savez_compressed(args.save_probs, **store)
            print(f"[saved] probs -> {args.save_probs}")


if __name__ == "__main__":
    main()
