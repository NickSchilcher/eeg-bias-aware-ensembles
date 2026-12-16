"""
HONEST augmented hyperparameter search — the val-objective counterpart to search_peek.py.

search_peek.py selects hyperparameters (incl. the aug/batch/D dims) by MAXIMISING mean
PEEKED test BAC under the full-train protocol. This driver searches the SAME augmented
space but maximises mean HONEST BAC: every subject trains on 232 (20% val holdout) and the
objective is the test BAC AT THE BEST-VAL EPOCH — selection never sees session E.

Reuses diagnose_ee.run_subject(full_train=False), so the training loop is byte-identical to
the honest single-model diagnostic; and reuses search_peek._peek_extra_space so the aug
search dims (aug_mult in {0,1,2,3}, batch_size in {16,32,64}, D in {2,3}) are IDENTICAL to
the peeked search. The ONLY difference between the two searches is the objective
(honest vs peeked).

WHY THIS EXISTS: augmentation only ever lived in the PEEKED search space (§2), so no honest,
augmentation-aware config exists — the 66.78% honest number is a NO-AUG default. The winners
of this search feed the FULLY end-to-end honest ensemble number
(`ensemble_honest --studies honest_aug ... --weight-on-val`), the honest counterpart to the
88.12% peeked ensemble that carries NO test-selection at ANY layer (epoch, weight, or config).

Own study/DB: {model}_{dataset}_honest_aug / optuna_{...}_honest_aug.db. Never touches the
honest leaderboard, the honest study, or any peek study. search.py / engine.py unmodified.

Resumable per chunk (--n-trials = how many MORE trials this invocation). Flags mirror
search_peek: --status, --best-final, --seed-default, --seeds, --epochs, --override, --top.

    # 20 honest-aug trials (all 9 subjects, seed 7, 500 ep), anchored on the default
    # (with --seed-default, trials 0-3 are a controlled aug ablation on the honest objective):
    python -m autosearch.search_honest_aug --model eegencoder --dataset 2a_ee \
           --seed-default --n-trials 20
    # inspect ranked trials, no training:
    python -m autosearch.search_honest_aug --model eegencoder --dataset 2a_ee --status
    # confirm the honest winner across seeds:
    python -m autosearch.search_honest_aug --model eegencoder --dataset 2a_ee \
           --best-final --seeds 7 11
    # cheap honest-aug search for the FBCNet member too:
    python -m autosearch.search_honest_aug --model fbcnet --dataset 2a_fb \
           --seed-default --n-trials 30
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path

import numpy as np
import optuna

from . import datamod
from .registry import get_entry
from .run_experiment import _parse_overrides
from .diagnose_ee import run_subject                     # honest/peeked/final evaluator (reused)
from .search_peek import _peek_extra_space, _enqueue_anchor   # SAME aug dims + anchor logic

DB_DIR = Path(os.environ.get("AUTOSEARCH_DB_DIR", "./results/autosearch"))


def _study_name(model, dataset):
    return f"{model}_{dataset}_honest_aug"


def _storage(model, dataset):
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DB_DIR}/optuna_{_study_name(model, dataset)}.db"


def evaluate_honest(model, dataset, cfg, subjects, seeds, epochs):
    """Honest-protocol eval: train on 232, select the epoch on val; return mean HONEST BAC
    (plus mean peeked/final alongside, for the inflation gap on the TUNED config). Reuses
    diagnose_ee.run_subject(full_train=False) so the recipe matches the honest diagnostic."""
    entry = get_entry(model)
    if entry["kind"] != "torch":
        raise SystemExit(f"search_honest_aug supports torch models only; '{model}' is {entry['kind']}")
    cfg = dict(cfg); cfg["epochs"] = epochs
    ids = datamod.subject_ids(dataset)
    if subjects:
        ids = [(s, sid) for (s, sid) in ids if s in subjects]
    hon, peek, fin, per = [], [], [], {}
    for s, sid in ids:
        hs, ps, fs = [], [], []
        for sd in seeds:
            h, p, f = run_subject(entry, dataset, s, cfg, sd, full_train=False)
            hs.append(h); ps.append(p); fs.append(f)
        mh, mp, mf = float(np.mean(hs)), float(np.mean(ps)), float(np.mean(fs))
        per[sid] = {"honest": mh, "peeked": mp, "final": mf}
        hon.append(mh); peek.append(mp); fin.append(mf)
    return {"mean_honest": float(np.mean(hon)), "mean_peeked": float(np.mean(peek)),
            "mean_final": float(np.mean(fin)), "per_subject": per}


def run_search(model, dataset, n_trials, subjects, seeds, epochs, overrides=None,
               seed_default=False):
    overrides = overrides or {}
    entry = get_entry(model)
    study = optuna.create_study(
        direction="maximize", study_name=_study_name(model, dataset),
        storage=_storage(model, dataset), load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if seed_default:
        _enqueue_anchor(study, entry, aug_search=True)    # anchor at each aug_mult (ablation)

    def objective(trial):
        # defaults <- searched hyperparams <- aug knob (same as peeked) <- run overrides
        cfg = {**entry["defaults"], **entry["space"](trial)}
        cfg.update(_peek_extra_space(trial, entry))
        cfg.update(overrides)
        try:
            res = evaluate_honest(model, dataset, cfg, subjects, tuple(seeds), epochs)
        except Exception as e:
            raise optuna.TrialPruned(str(e))
        # optimise HONEST; keep peeked/final alongside for the gap on the tuned config.
        trial.set_user_attr("mean_peeked", res["mean_peeked"])
        trial.set_user_attr("mean_final", res["mean_final"])
        trial.set_user_attr("per_subject", res["per_subject"])
        trial.set_user_attr("cfg", cfg)
        print(f"  [trial {trial.number}] aug={cfg.get('aug')}({cfg.get('aug_mult')}) "
              f"bs={cfg.get('batch_size')} D={cfg.get('D')}  "
              f"honest={res['mean_honest']*100:.2f}%  "
              f"(peeked={res['mean_peeked']*100:.2f}% final={res['mean_final']*100:.2f}%)",
              flush=True)
        return res["mean_honest"]

    subj = subjects or [s for s, _ in datamod.subject_ids(dataset)]
    print(f"[honest-aug-search] study={_study_name(model, dataset)}  subjects={subj}  "
          f"seeds={seeds}  epochs={epochs}  running {n_trials} more trial(s)")
    if overrides:
        print(f"[honest-aug-search] overrides: {overrides}")
    study.optimize(objective, n_trials=n_trials)

    b = study.best_trial
    print(f"\n[best] trial #{b.number}  mean_honest={study.best_value*100:.2f}%  "
          f"(peeked={b.user_attrs.get('mean_peeked', float('nan'))*100:.2f}%  "
          f"final={b.user_attrs.get('mean_final', float('nan'))*100:.2f}%)")
    print("[best cfg]", json.dumps(b.user_attrs.get("cfg", {}), default=str))
    return study


def best_final(model, dataset, seeds, epochs, overrides=None):
    """Re-run the study's best (honest-selected) config on ALL subjects and report the
    headline honest mean (plus peeked/final). Use more seeds here (e.g. 7 11)."""
    overrides = overrides or {}
    study = optuna.load_study(study_name=_study_name(model, dataset),
                              storage=_storage(model, dataset))
    cfg = {**study.best_trial.user_attrs.get("cfg", {}), **overrides}
    print(f"[honest-best-final] best trial #{study.best_trial.number}, cfg={cfg}")
    print(f"[honest-best-final] re-running ALL subjects  seeds={seeds}  epochs={epochs}")
    res = evaluate_honest(model, dataset, cfg, None, tuple(seeds), epochs)
    print(f"\nMEAN honest={res['mean_honest']*100:.2f}%  "
          f"(peeked={res['mean_peeked']*100:.2f}%  final={res['mean_final']*100:.2f}%)")
    print("per-subject honest:",
          " ".join(f"{k}:{v['honest']*100:.1f}" for k, v in res["per_subject"].items()))
    return res


def show_status(model, dataset, top=None):
    """Print the running best config + ranked completed trials. No training."""
    try:
        study = optuna.load_study(study_name=_study_name(model, dataset),
                                  storage=_storage(model, dataset))
    except Exception as e:
        print(f"[status] no study yet for {_study_name(model, dataset)} ({e})")
        return
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    print(f"[status] {_study_name(model, dataset)}: {len(completed)} completed, "
          f"{len(pruned)} pruned, {len(study.trials)} total")
    if not completed:
        return
    b = study.best_trial
    print(f"[best] trial #{b.number}  honest={b.value*100:.2f}%  "
          f"(peeked={b.user_attrs.get('mean_peeked', float('nan'))*100:.2f}%  "
          f"final={b.user_attrs.get('mean_final', float('nan'))*100:.2f}%)")
    print(f"[best cfg] {json.dumps(b.user_attrs.get('cfg', {}), default=str)}")
    ranked = sorted(completed, key=lambda t: t.value, reverse=True)
    n = top or len(ranked)
    print(f"\n{'rank':>4} {'trial':>6} {'honest':>9} {'peeked':>9} {'final':>9}")
    for i, t in enumerate(ranked[:n], 1):
        pk = t.user_attrs.get("mean_peeked", float("nan"))
        f = t.user_attrs.get("mean_final", float("nan"))
        print(f"{i:>4} {t.number:>6} {t.value*100:>8.2f}% {pk*100:>8.2f}% {f*100:>8.2f}%")


def main():
    ap = argparse.ArgumentParser(
        description="Honest augmented HP search: Optuna selects (incl. aug dims) on the "
                    "best-VAL-epoch test BAC (honest); session E is never used to select.")
    ap.add_argument("--model", default="eegencoder")
    ap.add_argument("--dataset", default="2a_ee")
    ap.add_argument("--n-trials", type=int, default=10,
                    help="how many MORE trials to run this invocation (resumable)")
    ap.add_argument("--subjects", type=int, nargs="*", default=None,
                    help="default: ALL subjects every trial")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7],
                    help="seed 7 during search; pass '7 11' for --best-final")
    ap.add_argument("--epochs", type=int, default=500,
                    help="keep at the paper's length (500 for EEGEncoder)")
    ap.add_argument("--override", nargs="*", default=[],
                    help="KEY=VALUE cfg patches, JSON-parsed (e.g. batch_size=32)")
    ap.add_argument("--seed-default", action="store_true",
                    help="on a fresh study, enqueue the default at every aug_mult in {0,1,2,3} "
                         "(a controlled augmentation ablation, now on the HONEST objective)")
    ap.add_argument("--status", action="store_true",
                    help="print running best + ranked completed trials, no training")
    ap.add_argument("--top", type=int, default=None, help="limit --status to top N trials")
    ap.add_argument("--best-final", action="store_true",
                    help="skip search; re-run stored best cfg on ALL subjects")
    args = ap.parse_args()

    overrides = _parse_overrides(args.override)
    if args.status:
        show_status(args.model, args.dataset, args.top)
    elif args.best_final:
        best_final(args.model, args.dataset, args.seeds, args.epochs, overrides)
    else:
        run_search(args.model, args.dataset, args.n_trials, args.subjects,
                   args.seeds, args.epochs, overrides, seed_default=args.seed_default)


if __name__ == "__main__":
    main()
