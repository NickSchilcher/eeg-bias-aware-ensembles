"""
Honest-vs-peeked diagnostic for ANY registered torch model on the 2a_ee data.

Trains the harness model per subject with the SAME recipe the engine uses
(resample_to, S&R aug, label_smoothing, Adam+weight_decay, val-based selection)
and records BOTH test numbers from a single run:

  * honest = test balanced-acc at the epoch with the best TRAIN-holdout
             validation BAC. This is what run_experiment / search / --best-final
             report; selection never sees the test set.
  * peeked = MAX test balanced-acc over all epochs. This is the baseline-paper
             style number (e.g. EEGEncoder main.py: best-of-500 measured directly
             on the evaluation session) -> test-peeking.

gap = peeked - honest = the inflation baked into peeked-style published numbers.

Self-contained: does NOT call engine.run_torch, so it works regardless of whether
the local engine.py has a track_peek branch. It reuses engine.sr_augment so
augmentation matches the training pipeline exactly.

Run (desktop, eegpt311, from the desktop_handoff directory):
    # EEGEncoder, default cfg, all 9 subjects, 500 epochs (original behaviour)
    python -m autosearch.diagnose_ee

    # Conformer, its Optuna-selected winner, matched prep, honest+peeked
    python -m autosearch.diagnose_ee --model conformer --use-best \
           --subjects 1 2 3 4 5 6 7 8 9 --epochs 300 --seeds 7 11

    # ATCNet from defaults with explicit overrides (no stored study needed)
    python -m autosearch.diagnose_ee --model atcnet --epochs 300 --seeds 7 11 \
           --override resample_to=1125 aug=false
"""
from __future__ import annotations
import argparse, time
import numpy as np
import optuna
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from . import datamod
from .engine import sr_augment
from .registry import get_entry
from .run_experiment import _parse_overrides
from .search import _storage


def _best_cfg(model, dataset):
    """Load the model's Optuna best config (as stored during search)."""
    study = optuna.load_study(study_name=f"{model}_{dataset}",
                              storage=_storage(model, dataset))
    cfg = study.best_trial.user_attrs.get("cfg")
    if cfg is None:
        raise SystemExit(f"no stored best cfg for {model}_{dataset} — run a search first")
    return dict(cfg)


def run_subject(entry, dataset, subject, cfg, seed, full_train=False):
    """Train one subject; return (honest_bac, peeked_bac, final_bac).

    honest = test BAC at the best-VALIDATION epoch (selection never sees test).
             Undefined (nan) when full_train=True, since there is no held-out val.
    peeked = MAX test BAC over all epochs -> the baseline-paper number.
    final  = test BAC at the LAST epoch -> same training, but NO selection at all.

    full_train=False (default): train on Xtr only (288 - 20% val = 232 trials).
    full_train=True: train on Xtr+Xval (all 288 session-T trials) and monitor only
        the test session. This is the literal literature protocol -- e.g. EEGEncoder's
        main.py trains on all of session T, treats session E as its "validation" set,
        and reports max-over-500-epochs accuracy on E.

    With full_train=True, (peeked - final) is PURE test-peek inflation: identical
    training run, identical data, the only difference is whether you were allowed to
    look at the test labels when choosing which epoch to report.
    """
    import random, os
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); os.environ["PYTHONHASHSEED"] = str(seed)

    dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    rs = cfg.get("resample_to", None)

    d = datamod.get_subject(dataset, subject,
                            use_ea=bool(cfg.get("use_ea", False)),
                            val_strategy=cfg.get("val_strategy"))
    nc = d["n_classes"]

    def prep(X):
        t = torch.tensor(np.asarray(X), dtype=torch.float32)
        if rs and t.shape[-1] != rs:
            t = F.interpolate(t, size=rs, mode="linear", align_corners=False)
        return t

    Xtr, ytr = prep(d["Xtr"]), torch.tensor(d["ytr"]).long()
    Xval, yval = prep(d["Xval"]), torch.tensor(d["yval"]).long()
    Xte, yte = prep(d["Xte"]), torch.tensor(d["yte"]).long()

    if full_train:
        # literature protocol: train on ALL of session T; session E is the only
        # monitored set (they call it "validation", it is the test set).
        Xtr = torch.cat([Xtr, Xval], 0)
        ytr = torch.cat([ytr, yval], 0)

    model = entry["build"](cfg, n_chans=d["n_chans"], n_classes=nc,
                           n_samples=Xtr.shape[-1]).to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=cfg.get("lr", 1e-3),
                           weight_decay=cfg.get("weight_decay", 0.0))
    bs = cfg.get("batch_size", 64)
    epochs = cfg.get("epochs", 300)
    ls = cfg.get("label_smoothing", 0.0)
    use_aug = cfg.get("aug", False)
    aug_mult = cfg.get("aug_mult", 1.0)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def bac(X, y):
        model.eval()
        preds = []
        for i in range(0, len(X), 256):
            preds.append(model(X[i:i+256].to(dev)).argmax(1).cpu())
        return balanced_accuracy_score(y.numpy(), torch.cat(preds).numpy())

    best_val, honest, peeked, final = -1.0, float("nan"), 0.0, 0.0
    try:
        for _ in range(epochs):
            if use_aug:
                xa, ya = sr_augment(Xtr.numpy(), ytr.numpy(), rng, multiplier=aug_mult)
                Xe = torch.cat([Xtr, torch.tensor(xa, dtype=torch.float32)], 0)
                ye = torch.cat([ytr, torch.tensor(ya).long()], 0)
            else:
                Xe, ye = Xtr, ytr
            perm = torch.randperm(len(Xe))
            model.train()
            for i in range(0, len(Xe), bs):
                idx = perm[i:i+bs]
                xb = Xe[idx].to(dev); yb = ye[idx].to(dev)
                loss = F.cross_entropy(model(xb), yb, label_smoothing=ls)
                opt.zero_grad(); loss.backward(); opt.step()
            t = bac(Xte, yte)
            peeked = max(peeked, t)
            final = t                      # last epoch wins; no selection at all
            if not full_train:
                v = bac(Xval, yval)        # honest selection signal (never sees test)
                if v > best_val:
                    best_val, honest = v, t
        return honest, peeked, final
    finally:
        import gc
        try:
            del model, opt
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="eegencoder")
    ap.add_argument("--dataset", default="2a_ee")
    ap.add_argument("--subjects", type=int, nargs="*", default=list(range(1, 10)))
    ap.add_argument("--epochs", type=int, default=500,
                    help="epochs to train (authoritative; overrides any cfg epochs)")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7])
    ap.add_argument("--use-best", action="store_true",
                    help="load the model's Optuna best cfg instead of ENTRY defaults")
    ap.add_argument("--override", nargs="*", default=[],
                    help="cfg overrides applied on top, e.g. resample_to=1125 aug=false")
    ap.add_argument("--full-train", action="store_true",
                    help="literature protocol: train on ALL 288 session-T trials "
                         "(no val holdout) and monitor only session E. Reports "
                         "peeked (max over epochs) vs final (last epoch).")
    args = ap.parse_args()

    entry = get_entry(args.model)
    if entry["kind"] != "torch":
        raise SystemExit(f"diagnose_ee supports torch models only; '{args.model}' is {entry['kind']}")

    cfg = _best_cfg(args.model, args.dataset) if args.use_best else dict(entry["defaults"])
    cfg = {**cfg, **_parse_overrides(args.override)}
    cfg["epochs"] = args.epochs   # --epochs is authoritative (run long to expose the peek)

    src = "optuna-best" if args.use_best else "defaults"
    mode = ("LITERATURE (train on all 288 session-T trials, monitor session E only)"
            if args.full_train else
            "HONEST (train on 232, 20% val holdout drives selection)")
    n_train = 288 if args.full_train else 232
    print(f"model={args.model} dataset={args.dataset} epochs={args.epochs} "
          f"seeds={args.seeds} cfg_source={src}")
    print(f"mode={mode}  n_train={n_train}")
    print(f"[cfg] {cfg}")
    if args.full_train:
        print(f"{'sub':>4} {'final(BAC)':>12} {'peeked(BAC)':>12} {'gap':>7} {'time':>7}")
    else:
        print(f"{'sub':>4} {'honest(BAC)':>12} {'peeked(BAC)':>12} {'gap':>7} {'time':>7}")

    H, P, Fi = [], [], []
    for s in args.subjects:
        hs, ps, fs = [], [], []
        t0 = time.time()
        for sd in args.seeds:
            h, p, f = run_subject(entry, args.dataset, s, cfg, sd,
                                  full_train=args.full_train)
            hs.append(h); ps.append(p); fs.append(f)
        h, p, f = float(np.mean(hs)), float(np.mean(ps)), float(np.mean(fs))
        H.append(h); P.append(p); Fi.append(f)
        ref = f if args.full_train else h
        print(f"A{s:02d} {ref*100:>11.2f}% {p*100:>11.2f}% {(p-ref)*100:>6.1f} "
              f"{time.time()-t0:>6.0f}s", flush=True)

    mp, mf = np.mean(P), np.mean(Fi)
    if args.full_train:
        print(f"\nMEAN final={mf*100:.2f}%  peeked={mp*100:.2f}%  "
              f"inflation={(mp-mf)*100:.1f} pts")
        print("peeked = the literature's reported number (max over epochs on the "
              "evaluation session).")
        print("final  = identical training run, last epoch, no selection. The gap is "
              "PURE test-peek inflation.")
    else:
        mh = np.mean(H)
        print(f"\nMEAN honest={mh*100:.2f}%  peeked={mp*100:.2f}%  "
              f"final={mf*100:.2f}%  inflation={(mp-mh)*100:.1f} pts")
        print("(peeked = baseline-paper style best-of-epochs on test; "
              "honest = real T->E generalization)")


if __name__ == "__main__":
    main()
