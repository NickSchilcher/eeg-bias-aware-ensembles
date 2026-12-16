"""
Optuna search driver. TPE sampler adapts configs from results so far. Resumable
(SQLite storage) so it can be run repeatedly by a scheduler.

    # cheap search: cap epochs + use a subject subset
    python -m autosearch.search --model eegencoder --dataset 2a_ee \
           --n-trials 40 --subjects 1 5 8 --seeds 7 --override epochs=150

    # then train the winning config at full length on ALL subjects + report test:
    python -m autosearch.search --model eegencoder --dataset 2a_ee \
           --best-final --seeds 7 11 --override epochs=500

Objective = mean VALIDATION balanced accuracy on the search subjects. Test set
is never seen during search.

--override KEY=VALUE ... patches the config for this run (values are JSON-parsed,
so epochs=150, aug=false, resample_to=null all work). During search it caps cost;
in --best-final it lets the winner train longer than the (capped) searched config.
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path

import optuna

from . import datamod, leaderboard
from .registry import get_entry
from .run_experiment import evaluate_config, _parse_overrides

# Optuna's SQLite store needs a filesystem that supports locking. Local disk is
# fine (e.g. the desktop C drive). On a network/synced drive, set the env var
# AUTOSEARCH_DB_DIR to a local path to avoid a sqlite "disk I/O error".
DB_DIR = Path(os.environ.get("AUTOSEARCH_DB_DIR", "./results/autosearch"))


def _storage(model, dataset):
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DB_DIR}/optuna_{model}_{dataset}.db"


def run_search(model, dataset, n_trials, subjects, seeds, overrides=None):
    overrides = overrides or {}
    entry = get_entry(model)
    study = optuna.create_study(
        direction="maximize", study_name=f"{model}_{dataset}",
        storage=_storage(model, dataset), load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    def objective(trial):
        # defaults <- searched hyperparams <- run overrides (e.g. capped epochs)
        cfg = {**entry["defaults"], **entry["space"](trial), **overrides}
        try:
            res = evaluate_config(model, dataset, cfg, subjects, tuple(seeds), final=False)
        except Exception as e:
            # invalid combo (e.g. heads not dividing dim) -> prune
            raise optuna.TrialPruned(str(e))
        trial.set_user_attr("test_bac", res["mean_test_bac"])
        trial.set_user_attr("cfg", cfg)
        return res["mean_val_bac"]

    if overrides:
        print(f"[search] overrides: {overrides}")
    study.optimize(objective, n_trials=n_trials)
    print(f"\n[best] val_BAC={study.best_value:.4f}")
    print("[best cfg]", json.dumps(study.best_trial.user_attrs.get("cfg", {}), default=str))
    return study


def best_final(model, dataset, seeds, overrides=None):
    """Re-evaluate the study's best config on ALL subjects and report test BAC.
    Overrides are applied ON TOP of the stored best cfg, so you can bump epochs
    back up (e.g. --override epochs=500) for the final full-length training."""
    overrides = overrides or {}
    study = optuna.load_study(study_name=f"{model}_{dataset}", storage=_storage(model, dataset))
    cfg = {**study.best_trial.user_attrs.get("cfg", {}), **overrides}
    print(f"[best-final] cfg={cfg}")
    res = evaluate_config(model, dataset, cfg, subjects=None, seeds=tuple(seeds), final=True)
    row = leaderboard.make_row(model, dataset,
                               [s for s, _ in datamod.subject_ids(dataset)], seeds, res, cfg, final=True)
    leaderboard.append(row)
    print(f"[best-final] test_BAC={res['mean_test_bac']:.4f}  kappa={res['mean_test_kappa']:.4f}")
    print("per-subject:", " ".join(f"{k}:{v['test_bac']*100:.1f}" for k, v in res["per_subject"].items()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="2b")
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--subjects", type=int, nargs="*", default=[2, 4, 8],
                    help="subset for fast search (one good, one medium, one hard)")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7, 11])
    ap.add_argument("--override", nargs="*", default=[],
                    help="KEY=VALUE cfg patches, JSON-parsed (e.g. epochs=150 aug=false)")
    ap.add_argument("--best-final", action="store_true",
                    help="skip search; evaluate stored best config on all subjects")
    args = ap.parse_args()

    overrides = _parse_overrides(args.override)
    if args.best_final:
        best_final(args.model, args.dataset, args.seeds, overrides)
    else:
        run_search(args.model, args.dataset, args.n_trials, args.subjects, args.seeds, overrides)


if __name__ == "__main__":
    main()
