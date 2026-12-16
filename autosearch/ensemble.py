"""
Average-probability ensemble of two or more models' best configs.

Loads each model's best config from its Optuna study, trains it (refit on
train+val, like --best-final), takes the test-set softmax, and averages the
probabilities across all models x seeds. Selection already happened on the
session-level validation set inside each study, and the ensemble is a FIXED
average (no weights tuned on test), so this stays honest.

    python -m autosearch.ensemble --models conformer atcnet --dataset 2b \
           --seeds 7 11 --epochs 300

Appends a row to the leaderboard tagged "ens(conformer+atcnet)".
"""
from __future__ import annotations
import argparse, time
import numpy as np
import optuna

from . import datamod, engine, metrics, leaderboard
from .registry import get_entry
from .search import _storage


def _best_cfg(model, dataset):
    study = optuna.load_study(study_name=f"{model}_{dataset}", storage=_storage(model, dataset))
    cfg = study.best_trial.user_attrs.get("cfg")
    if cfg is None:
        raise SystemExit(f"no stored best cfg for {model}_{dataset} — run a search first")
    return dict(cfg)


def run(models, dataset, seeds, epochs=None):
    entries = {m: get_entry(m) for m in models}
    for m in models:
        if entries[m]["kind"] != "torch":
            raise SystemExit(f"ensemble supports torch models only; '{m}' is {entries[m]['kind']}")
    cfgs = {m: _best_cfg(m, dataset) for m in models}
    if epochs:
        for c in cfgs.values():
            c["epochs"] = epochs

    ids = datamod.subject_ids(dataset)
    per_subject, bacs, kaps = {}, [], []
    t0 = time.time()
    for s, sid in ids:
        probs, yte, nc = [], None, None
        for m in models:
            cfg = cfgs[m]
            data = datamod.get_subject(dataset, s, use_ea=bool(cfg.get("use_ea", True)),
                                       val_strategy=cfg.get("val_strategy"))
            yte, nc = data["yte"], data["n_classes"]
            for seed in seeds:
                _, _, p = engine.run_torch(entries[m]["build"], cfg, data, nc,
                                           seed=seed, fit_on_trainval=True, return_proba=True)
                probs.append(p)
        P = np.mean(probs, axis=0)                       # average softmax over models x seeds
        mm = metrics.compute(yte, P.argmax(1), P, nc)
        per_subject[sid] = mm["balanced_accuracy"]
        bacs.append(mm["balanced_accuracy"]); kaps.append(mm["cohen_kappa"])
        print(f"  {sid}: test BAC {mm['balanced_accuracy']*100:.1f}")

    mean_bac, mean_kap = float(np.mean(bacs)), float(np.mean(kaps))
    tag = "ens(" + "+".join(models) + ")"
    res = {"mean_val_bac": float("nan"), "mean_test_bac": mean_bac,
           "mean_test_kappa": mean_kap,
           "per_subject": {k: {"test_bac": v} for k, v in per_subject.items()}}
    row = leaderboard.make_row(tag, dataset, [s for s, _ in ids], seeds, res, cfgs, final=True)
    leaderboard.append(row)
    print(f"\n[{tag}] test_BAC={mean_bac:.4f}  kappa={mean_kap:.4f}  ({time.time()-t0:.0f}s)")
    print("per-subject:", " ".join(f"{k}:{v*100:.1f}" for k, v in per_subject.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--dataset", default="2b")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7, 11])
    ap.add_argument("--epochs", type=int, default=None, help="override epochs for all members")
    args = ap.parse_args()
    print(f"[ensemble] models={args.models} dataset={args.dataset} seeds={args.seeds} epochs={args.epochs}")
    run(args.models, args.dataset, args.seeds, args.epochs)


if __name__ == "__main__":
    main()
