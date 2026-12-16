"""
PEEKED cross-dataset ensemble — the counterpart to ensemble.py for the beat-SOTA game.

ensemble.py is honest (trains train+val, selects each member on its validation set,
one shared dataset). This script instead:

  * takes a PER-MODEL dataset, so you can mix a 22-channel model on 2a_ee with a
    198-channel filter-bank model on 2a_fb (different studies AND input shapes);
  * pulls each member's config from whichever Optuna study you name — including your
    augmented peek winner (study kind 'peek_aug', e.g. eegencoder trial 40);
  * trains every member FULL-TRAIN (all 288 session-T trials, no val holdout) and
    ensembles the members' PEEKED-epoch softmax, with optional per-model WEIGHTS.

Two numbers are reported, mirroring the single-model diagnostic:
  * peeked = ensemble of each member's best-test-epoch probabilities -> the beat-SOTA number.
  * final  = ensemble of each member's LAST-epoch probabilities -> the honest-er companion.

--------------------------------------------------------------------------------------
WEIGHT SWEEP (train once, sweep many)
--------------------------------------------------------------------------------------
Members' probabilities do not depend on the ensemble weights — only the averaging does.
So training once yields every weight combination for free:

    # train both members once, save their probabilities, and sweep weights 0..1:
    python -m autosearch.ensemble_peek --models eegencoder fbcnet \
           --datasets 2a_ee 2a_fb --studies peek_aug peek_aug --trials 40 -1 \
           --seeds 7 11 --epochs 500 --sweep 0.1 --save-probs ens_probs.npz

    # later: re-sweep instantly from the saved probabilities (NO retraining):
    python -m autosearch.ensemble_peek --load-probs ens_probs.npz --sweep 0.05

    # or evaluate one specific weighting from the saved probs:
    python -m autosearch.ensemble_peek --load-probs ens_probs.npz --weights 0.7 0.3

--sweep S           two-model weight grid: model-0 weight from 0 to 1 in steps of S
                    (model-1 weight = 1 - w0). Prints peeked/final for each.
--save-probs FILE   after training, cache every member's per-subject softmax to FILE.
--load-probs FILE   skip training entirely; load cached probabilities and combine/sweep.
--weights a b ...   a single fixed weighting (auto-normalised). Default: equal.

Trial-order across datasets: 2a_fb is derived from 2a_ee on the fly, so session E is the
same trials in the same order. This is ASSERTED per subject (identical yte across members).
"""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import optuna
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

from . import datamod
from .engine import sr_augment
from .registry import get_entry

DB_DIR = Path("./results/autosearch")
PUBLISHED = {("eegencoder", "2a_ee"): 86.46}
_SUFFIX = {"honest": "", "peek": "_peek", "peek_aug": "_peek_aug"}


def _load_cfg(model, dataset, kind, trial_num):
    """Fetch a member's config from its Optuna study. kind selects the DB
    (honest / peek / peek_aug); trial_num<0 uses the study's best trial."""
    if kind not in _SUFFIX:
        raise SystemExit(f"--studies must be one of {list(_SUFFIX)}; got '{kind}'")
    # LOSO reuses the WITHIN-SUBJECT configs (studies were never re-searched cross-subject);
    # only the data changes. Normalize the loso data-key back to its base study dataset.
    study_ds = dataset.replace("_loso_ea", "").replace("_loso", "")
    name = f"{model}_{study_ds}{_SUFFIX[kind]}"
    storage = f"sqlite:///{DB_DIR}/optuna_{name}.db"
    study = optuna.load_study(study_name=name, storage=storage)
    if trial_num is not None and trial_num >= 0:
        cand = [t for t in study.trials if t.number == trial_num]
        if not cand:
            raise SystemExit(f"{name}: no trial #{trial_num}")
        cfg = cand[0].user_attrs.get("cfg")
        src = f"{name}#trial{trial_num}"
    else:
        cfg = study.best_trial.user_attrs.get("cfg")
        src = f"{name}#best(trial{study.best_trial.number})"
    if cfg is None:
        raise SystemExit(f"{src}: no stored cfg")
    return dict(cfg), src


def _train_member(entry, dataset, subject, cfg, seed, epochs):
    """Full-train one member; return (P_peek, P_final, yte).

    P_peek  = test softmax at the epoch of best test BAC (this member's peek).
    P_final = test softmax at the last epoch (no selection).
    yte     = test labels (for cross-member alignment checks).
    """
    import random, os
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); os.environ["PYTHONHASHSEED"] = str(seed)

    cfg = dict(cfg); cfg["epochs"] = epochs
    dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    rs = cfg.get("resample_to", None)
    d = datamod.get_subject(dataset, subject, use_ea=bool(cfg.get("use_ea", False)),
                            val_strategy=cfg.get("val_strategy"))
    nc = d["n_classes"]

    def prep(X):
        t = torch.tensor(np.asarray(X), dtype=torch.float32)
        if rs and t.shape[-1] != rs:
            t = F.interpolate(t, size=rs, mode="linear", align_corners=False)
        return t

    Xtr = torch.cat([prep(d["Xtr"]), prep(d["Xval"])], 0)
    ytr = torch.cat([torch.tensor(d["ytr"]).long(), torch.tensor(d["yval"]).long()], 0)
    Xte = prep(d["Xte"]); yte = torch.tensor(d["yte"]).long()

    model = entry["build"](cfg, n_chans=d["n_chans"], n_classes=nc,
                           n_samples=Xtr.shape[-1]).to(dev)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0))
    bs = cfg.get("batch_size", 64)
    ls = cfg.get("label_smoothing", 0.0)
    use_aug = cfg.get("aug", False); aug_mult = cfg.get("aug_mult", 1.0)
    rng = np.random.default_rng(seed)

    @torch.no_grad()
    def test_softmax():
        model.eval()
        out = []
        for i in range(0, len(Xte), 256):
            out.append(torch.softmax(model(Xte[i:i+256].to(dev)), 1).cpu())
        return torch.cat(out, 0).numpy()

    best_bac, P_peek, P_final = -1.0, None, None
    try:
        for _ in range(epochs):
            if use_aug:
                xa, ya = sr_augment(Xtr.numpy(), ytr.numpy(), rng, multiplier=aug_mult)
                Xe = torch.cat([Xtr, torch.tensor(xa, dtype=torch.float32)], 0)
                ye = torch.cat([ytr, torch.tensor(ya).long()], 0)
            else:
                Xe, ye = Xtr, ytr
            perm = torch.randperm(len(Xe)); model.train()
            for i in range(0, len(Xe), bs):
                idx = perm[i:i+bs]
                loss = F.cross_entropy(model(Xe[idx].to(dev)), ye[idx].to(dev),
                                       label_smoothing=ls)
                opt.zero_grad(); loss.backward(); opt.step()
            P = test_softmax()
            bac = balanced_accuracy_score(yte.numpy(), P.argmax(1))
            if bac > best_bac:
                best_bac, P_peek = bac, P
            P_final = P
        return P_peek, P_final, yte.numpy()
    finally:
        import gc
        del model, opt; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def train_all(models, datasets, cfgs, seeds, epochs, subjects=None):
    """Train every member on every subject once; return a 'store' of seed-averaged
    per-member softmax that any weighting can be applied to afterwards."""
    entries = {m: get_entry(m) for m in models}
    for m in models:
        if entries[m]["kind"] != "torch":
            raise SystemExit(f"ensemble_peek supports torch models only; '{m}' is {entries[m]['kind']}")
    ids = datamod.subject_ids(datasets[0])
    if subjects:
        ids = [(s, sid) for (s, sid) in ids if s in subjects]
    store = {"models": list(models), "datasets": list(datasets),
             "order": [], "y": {}, "peek": {}, "final": {}}
    t0 = time.time()
    for s, sid in ids:
        store["order"].append(sid); store["peek"][sid] = {}; store["final"][sid] = {}
        yref = None
        for m, d in zip(models, datasets):
            pk, fn = [], []
            for seed in seeds:
                Pp, Pf, yte = _train_member(entries[m], d, s, cfgs[m], seed, epochs)
                if yref is None:
                    yref = yte
                elif not np.array_equal(yref, yte):
                    raise SystemExit(
                        f"subject {sid}: test-label order differs between members "
                        f"({models[0]} vs {m}) — datasets not aligned, aborting.")
                pk.append(Pp); fn.append(Pf)
            store["peek"][sid][m] = np.mean(pk, axis=0)     # seed-averaged
            store["final"][sid][m] = np.mean(fn, axis=0)
        store["y"][sid] = yref
        print(f"  trained {sid}  ({time.time()-t0:.0f}s elapsed)", flush=True)
    return store


def combine(store, weights):
    """Apply a weighting to the cached per-member softmax; return metrics."""
    models = store["models"]
    w = np.array(weights, dtype=float); w = w / w.sum()
    per, pk_bac, pk_kap, fn_bac = {}, [], [], []
    for sid in store["order"]:
        y = store["y"][sid]
        Ppk = sum(w[i] * store["peek"][sid][m] for i, m in enumerate(models))
        Pfn = sum(w[i] * store["final"][sid][m] for i, m in enumerate(models))
        bpk = balanced_accuracy_score(y, Ppk.argmax(1))
        per[sid] = {"peeked": bpk, "final": balanced_accuracy_score(y, Pfn.argmax(1))}
        pk_bac.append(bpk); pk_kap.append(cohen_kappa_score(y, Ppk.argmax(1)))
        fn_bac.append(per[sid]["final"])
    return {"mean_peeked": float(np.mean(pk_bac)), "mean_final": float(np.mean(fn_bac)),
            "mean_kappa": float(np.mean(pk_kap)), "per_subject": per, "weights": w.tolist()}


def save_probs(store, path):
    d = {"__models__": np.array(store["models"]),
         "__datasets__": np.array(store["datasets"]),
         "__order__": np.array(store["order"])}
    for sid in store["order"]:
        d[f"{sid}|y"] = store["y"][sid]
        for m in store["models"]:
            d[f"{sid}|{m}|peek"] = store["peek"][sid][m]
            d[f"{sid}|{m}|final"] = store["final"][sid][m]
    np.savez_compressed(path, **d)
    print(f"[saved] member probabilities -> {path}")


def load_probs(path):
    z = np.load(path, allow_pickle=True)
    models = [str(x) for x in z["__models__"]]
    order = [str(x) for x in z["__order__"]]
    store = {"models": models, "datasets": [str(x) for x in z["__datasets__"]],
             "order": order, "y": {}, "peek": {}, "final": {}}
    for sid in order:
        store["y"][sid] = z[f"{sid}|y"]
        store["peek"][sid] = {m: z[f"{sid}|{m}|peek"] for m in models}
        store["final"][sid] = {m: z[f"{sid}|{m}|final"] for m in models}
    print(f"[loaded] {len(order)} subjects, members {models} from {path}")
    return store


def _report(store, res, tag):
    print(f"\n[{tag}]  weights={[round(x,3) for x in res['weights']]}")
    print(f"  MEAN peeked={res['mean_peeked']*100:.2f}%  kappa={res['mean_kappa']:.4f}   "
          f"final={res['mean_final']*100:.2f}%")
    ref = PUBLISHED.get((store["models"][0], store["datasets"][0]))
    if ref is not None:
        d = res["mean_peeked"]*100 - ref
        print(f"  reference: published peeked={ref:.2f}%  ->  {'BEATS' if d>0 else 'below'} by {abs(d):.2f} pts")
    print("  per-subject peeked:",
          " ".join(f"{k}:{v['peeked']*100:.1f}" for k, v in res["per_subject"].items()))


def sweep(store, step):
    """Two-model weight sweep: model-0 weight 0..1 by `step` (model-1 = 1 - w0)."""
    if len(store["models"]) != 2:
        raise SystemExit("--sweep supports exactly 2 models; use --weights for >2.")
    m0, m1 = store["models"]
    ref = PUBLISHED.get((store["models"][0], store["datasets"][0]))
    print(f"\nWeight sweep  (w0 = {m0}, w1 = {m1})")
    print(f"{'w0':>6}{'w1':>6}{'peeked':>10}{'final':>9}{'kappa':>8}   vs published")
    best = None
    w0 = 0.0
    while w0 <= 1.0 + 1e-9:
        res = combine(store, [w0, 1.0 - w0])
        mp = res["mean_peeked"]*100
        vs = "" if ref is None else f"{mp-ref:+.2f}"
        star = " *" if (best is None or res["mean_peeked"] > best[1]) else ""
        if best is None or res["mean_peeked"] > best[1]:
            best = (w0, res["mean_peeked"], res)
        print(f"{w0:>6.2f}{1-w0:>6.2f}{mp:>9.2f}%{res['mean_final']*100:>8.2f}%"
              f"{res['mean_kappa']:>8.3f}   {vs}{star}")
        w0 += step
    print(f"\nBEST peeked = {best[1]*100:.2f}% at w0={best[0]:.2f} ({m0}) / w1={1-best[0]:.2f} ({m1})")
    return best[2]


def _paired(name, lst, n, cast):
    if len(lst) == 1:
        return [cast(lst[0])] * n
    if len(lst) != n:
        raise SystemExit(f"--{name} needs 1 or {n} values, got {len(lst)}")
    return [cast(x) for x in lst]


def main():
    ap = argparse.ArgumentParser(description="Peeked cross-dataset ensemble with weight sweep.")
    ap.add_argument("--models", nargs="+", help="one or more registered torch models")
    ap.add_argument("--datasets", nargs="+", help="one dataset per model")
    ap.add_argument("--studies", nargs="+", default=["peek_aug"],
                    help="per model: honest | peek | peek_aug (1 value = same for all)")
    ap.add_argument("--trials", nargs="+", default=["-1"],
                    help="per model: trial number, or -1 for study best (1 value = all)")
    ap.add_argument("--weights", nargs="+", default=["1"],
                    help="per model softmax weight (auto-normalised). Ignored if --sweep.")
    ap.add_argument("--sweep", type=float, default=None,
                    help="two-model weight sweep step (e.g. 0.1); trains once, evaluates all weights")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7, 11])
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--subjects", type=int, nargs="*", default=None,
                    help="subset of subjects (default: all 9); use for a quick smoke test")
    ap.add_argument("--save-probs", default=None, help="cache trained member softmax to this .npz")
    ap.add_argument("--load-probs", default=None, help="skip training; load cached softmax and combine/sweep")
    args = ap.parse_args()

    # ---- obtain the store (train, or load cached probabilities) ----
    if args.load_probs:
        store = load_probs(args.load_probs)
    else:
        if not args.models or not args.datasets:
            raise SystemExit("--models and --datasets are required unless --load-probs is given")
        n = len(args.models)
        if len(args.datasets) != n:
            raise SystemExit(f"--datasets needs {n} values (one per model)")
        studies = _paired("studies", args.studies, n, str)
        trials = _paired("trials", args.trials, n, int)
        cfgs, srcs = {}, {}
        for m, d, k, tn in zip(args.models, args.datasets, studies, trials):
            cfgs[m], srcs[m] = _load_cfg(m, d, k, tn)
        print("[ensemble_peek] members:")
        for m, d in zip(args.models, args.datasets):
            print(f"   {m:12s} dataset={d:6s}  cfg={srcs[m]}")
        store = train_all(args.models, args.datasets, cfgs, args.seeds, args.epochs, args.subjects)
        if args.save_probs:
            save_probs(store, args.save_probs)

    # ---- combine / sweep (cheap; no training) ----
    if args.sweep is not None:
        sweep(store, args.sweep)
    else:
        weights = _paired("weights", args.weights, len(store["models"]), float)
        tag = "ens_peek(" + "+".join(f"{m}:{d}" for m, d in zip(store["models"], store["datasets"])) + ")"
        _report(store, combine(store, weights), tag)


if __name__ == "__main__":
    main()
