"""
AaD (Attracting and Dispersing; Yang et al., NeurIPS 2022) source-free adaptation for EEGEncoder.
=================================================================================================
Why this exists: SHOT's objective is GLOBAL -- per-trial confidence plus a balanced batch marginal,
with pseudo-labels from class centroids. On a subject like A02 a wrong but confident cluster
(Tongue <-> Left hand) gets reinforced. AaD instead uses LOCAL structure: each held-out trial is
pulled towards the predictions of its K nearest neighbours in feature space (attract) and pushed
away from the predictions of the other trials in the batch (disperse). No centroids, no entropy,
no pseudo-labels.

Everything else is identical to `loso_shot.py`, deliberately, so the two are comparable:
  * same checkpoint blobs (cross-subject `tent_ckpts*.pt` or within-subject `ws_*_eegencoder_s7.pt`);
  * BN in train mode (test-batch stats = AdaBN), dropout off, classifier heads FROZEN, rest adapted;
  * steps = adaptation epochs, steps=0 == pure AdaBN (built-in anchor, can't regress below it);
  * steps selected leave-one-fold-out (`lofo_select`), same printout, same `--save-probs` format.
Zero calibration: no target label is ever used.

AaD knobs are FIXED at the published defaults and are NOT swept here (K=5, alpha=1, decay beta=0.75,
lr=1e-3 as for SHOT). Only the number of epochs is selected, leave-one-fold-out.

Loss per batch B (p = softmax, f = L2-normalised penultimate feature, bank = all target trials):
    attract  = - mean_i  sum_{k in kNN(i)}  p_i . s_k          (s_k = banked prediction of neighbour k)
    disperse =   mean_i  sum_{j in B, j != i} p_i . p_j
    loss     = attract + lambda(t) * disperse,   lambda(t) = alpha * (1 + 10 t / T) ** (-beta)
The feature/prediction bank is initialised with one AdaBN forward pass and updated per batch.

RUN (from desktop_handoff, env eegpt311; checkpoint sweep, no training):
    :: smoke on two subjects first
    python -m autosearch.loso_aad --load-ckpt tent_ckpts.pt --subjects 2 5 --steps 0 1
    :: full sweep, same grid as the SHOT headline
    python -m autosearch.loso_aad --load-ckpt tent_ckpts.pt --steps 0 1 3 5 10 20 30 50 --save-probs ens_aad_tent_ckpts.npz
"""
from __future__ import annotations
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from .registry import get_entry
from .ckpt_data import fold_test
from .loso_tta_bundle import bac, _load_model, _predict_adabn_trainmode, lofo_select
from .loso_shot import _forward_zlogits, _configure_shot


def aad_predict(build_fn, state, cfg, nch, ncl, X, steps, lr, K, alpha, decay, dev, bs=128):
    """AdaBN base, then `steps` epochs of AaD encoder adaptation; return test softmax.
    steps=0 -> pure AdaBN. Model rebuilt fresh per call, so no cross-fold or cross-step leakage."""
    model = _load_model(build_fn, state, cfg, nch, ncl, X, dev)
    if steps <= 0:
        return _predict_adabn_trainmode(model, X, dev)
    enc = _configure_shot(model)                      # BN train, dropout off, heads frozen
    opt = torch.optim.Adam(enc, lr=lr)
    Xd = X.to(dev)
    n = Xd.shape[0]
    Kn = min(K, n - 1)
    with torch.no_grad():                             # initialise the memory bank
        z, lg = _forward_zlogits(model, Xd)
        bankF = F.normalize(z, dim=1).detach().clone()
        bankS = torch.softmax(lg, 1).detach().clone()
    T = steps * ((n + bs - 1) // bs)
    t = 0
    for _ in range(steps):
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() < 2:                       # disperse term and BN need >= 2 trials
                continue
            z, logits = _forward_zlogits(model, Xd[idx])
            p = torch.softmax(logits, 1)
            f = F.normalize(z, dim=1)
            with torch.no_grad():
                bankF[idx] = f.detach()
                bankS[idx] = p.detach()
                sim = f @ bankF.t()                                   # (B, n) cosine
                sim[torch.arange(idx.numel(), device=dev), idx] = -2.0  # exclude self
                nn_idx = sim.topk(Kn, dim=1).indices                  # (B, K)
                s_nn = bankS[nn_idx]                                  # (B, K, C)
            attract = -(p.unsqueeze(1) * s_nn).sum(-1).sum(1).mean()
            M = p @ p.t()
            M = M - torch.diag_embed(torch.diagonal(M))               # drop i == j
            disperse = M.sum(1).mean()
            lam = alpha * (1.0 + 10.0 * t / max(T, 1)) ** (-decay)
            loss = attract + lam * disperse
            opt.zero_grad(); loss.backward(); opt.step()
            t += 1
    with torch.no_grad():
        probs = torch.softmax(model(Xd), 1).cpu().numpy()             # BN train -> test-batch stats
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs


def main():
    ap = argparse.ArgumentParser(description="AaD source-free encoder adaptation on loso checkpoints.")
    ap.add_argument("--load-ckpt", default="tent_ckpts.pt")
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 1, 3, 5, 10, 20, 30, 50],
                    help="AaD adaptation epochs to sweep (0 == pure AdaBN); selected leave-one-fold-out")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--K", type=int, default=5, help="nearest neighbours (fixed, published default)")
    ap.add_argument("--alpha", type=float, default=1.0, help="disperse weight (fixed)")
    ap.add_argument("--decay", type=float, default=0.75, help="disperse-weight decay exponent (fixed)")
    ap.add_argument("--subjects", type=int, nargs="*", default=None)
    ap.add_argument("--save-probs", default=None)
    args = ap.parse_args()

    # refuse to overwrite BEFORE doing any compute (unlike loso_shot, which checks at the end)
    if args.save_probs and os.path.exists(args.save_probs):
        raise SystemExit(f"[abort] {args.save_probs} exists -- pass a fresh --save-probs name.")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    build_fn = get_entry("eegencoder")["build"]
    blob = torch.load(args.load_ckpt, map_location="cpu", weights_only=False)
    cfg = blob["cfg"]; fd = blob["folds"]
    order = [sid for sid in fd if (args.subjects is None or int(sid[1:]) in args.subjects)]
    outliers = {"A02", "A05", "A06"}
    oi = [i for i, sid in enumerate(order) if sid in outliers]
    store = {}
    base, adabn = [], []
    aad = {s: [] for s in args.steps}

    print(f"[aad] {len(order)} folds from {args.load_ckpt}: {order}")
    print(f"   dev={dev}  steps={args.steps}  lr={args.lr}  K={args.K}  alpha={args.alpha}  "
          f"decay={args.decay}\n")

    for sid in order:
        c = fd[sid]; X, y = fold_test(blob, sid)
        store[f"{sid}|y"] = y; store[f"{sid}|baseline"] = c["P_base"]
        base.append(bac(y, c["P_base"]))
        m = _load_model(build_fn, c["state"], cfg, c["nch"], c["ncl"], X, dev)
        p_ada = _predict_adabn_trainmode(m, X, dev); adabn.append(bac(y, p_ada))
        store[f"{sid}|adabn"] = p_ada
        del m
        for s in args.steps:
            p = aad_predict(build_fn, c["state"], cfg, c["nch"], c["ncl"], X,
                            s, args.lr, args.K, args.alpha, args.decay, dev)
            aad[s].append(bac(y, p)); store[f"{sid}|aad|{s}"] = p
        print(f"  done {sid}", flush=True)

    print("\n" + "=" * 60)
    print(f"ANCHORS  baseline={np.mean(base):.1f}  adabn={np.mean(adabn):.1f}  "
          f"(must match loso_shot's baseline / s0 for the same checkpoint)")
    print("\n== AaD (encoder adapt; s0 == AdaBN) ==")
    print("fold  " + "".join(f"{('s'+str(s)):>9}" for s in aad))
    for i, sid in enumerate(order):
        mark = " *" if sid in outliers else ""
        print(f"{sid:5} " + "".join(f"{aad[s][i]:9.1f}" for s in aad) + mark)
    print("MEAN  " + "".join(f"{np.mean(aad[s]):9.1f}" for s in aad))
    if oi:
        print("OUTL  " + "".join(f"{np.mean([aad[s][i] for i in oi]):9.1f}" for s in aad))
    picks, chosen = lofo_select(aad, order)
    print(f"LOFO-honest mean = {np.mean(picks):.1f}  (picks: "
          + ", ".join(f"{order[i]}:{chosen[i]}" for i in range(len(order))) + ")")

    if args.save_probs:
        store["__folds__"] = np.array(order); store["__steps__"] = np.array(args.steps)
        np.savez_compressed(args.save_probs, **store)
        print(f"[saved] probs -> {args.save_probs}")


if __name__ == "__main__":
    main()
