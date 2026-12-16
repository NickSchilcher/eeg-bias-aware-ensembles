"""
PEEKING hyperparameter search — the deliberately-inflated counterpart to search.py.

Where search.py selects hyperparameters on the 20%-of-train VALIDATION holdout and
never lets Optuna see the test set, this driver does the opposite on purpose, to
measure the true test-peek ceiling of a faithful reimplementation:

  * PROTOCOL = literature / full-train. Every subject trains on ALL 288 session-T
    trials (no val holdout) and monitors ONLY session E — identical to the recipe
    diagnose_ee.py --full-train uses (in fact it reuses run_subject from there, so
    the training loop is byte-identical).
  * OBJECTIVE = mean PEEKED test BAC over the search subjects. "peeked" = the MAX
    test balanced-accuracy over all epochs, i.e. the exact number published papers
    report (e.g. EEGEncoder main.py: best-of-500 measured on the evaluation session).
    Optuna maximizes this, so BOTH the epoch AND the hyperparameters are chosen by
    looking at the test set. This is strictly more test-exploitation than the
    published protocol (which fixes an architecture and only peeks the epoch) — so
    beating a published number here says the peek CEILING is higher, not that the
    model is better. That framing is the point.
  * Each trial ALSO logs mean FINAL (last-epoch) test BAC as a user_attr, so you can
    read the peeked-vs-final gap on the TUNED config, not just on defaults.

Fully separate from the honest pipeline: its own study name (`<model>_<dataset>_peek`)
and its own SQLite DB (`optuna_<model>_<dataset>_peek.db`). It never writes the honest
leaderboard.csv and never touches the honest study. search.py / run_experiment.py /
engine.py are unmodified.

Resumable, per-chunk. --n-trials is how many MORE trials to run this invocation, not a
cap: the SQLite study is loaded with load_if_exists=True and the TPE sampler adapts
from every completed trial. So you can run in chunks and inspect between them:

    # from desktop_handoff, env eegpt311. Run 10 trials (all 9 subjects, seed 7, 500 ep):
    python -m autosearch.search_peek --model eegencoder --dataset 2a_ee --n-trials 10

    # inspect without training: running best + ranked completed trials
    python -m autosearch.search_peek --model eegencoder --dataset 2a_ee --status

    # run 10 more — TPE continues from the first 10
    python -m autosearch.search_peek --model eegencoder --dataset 2a_ee --n-trials 10

    # confirm the winner across more seeds for the headline number
    python -m autosearch.search_peek --model eegencoder --dataset 2a_ee --best-final \
           --seeds 7 11 --epochs 500

--override KEY=VALUE ... patches the config (JSON-parsed) for search/best-final, same
as search.py. --epochs is authoritative and is what makes peeked comparable to a
published best-of-N number, so keep it at the paper's length (500 for EEGEncoder).
"""
from __future__ import annotations
import argparse, json, os
from pathlib import Path

import numpy as np
import optuna

from . import datamod
from .registry import get_entry
from .run_experiment import _parse_overrides
from .diagnose_ee import run_subject   # full-train peeked/final evaluator, reused verbatim

# Separate DB dir/file from the honest study so the two never collide.
DB_DIR = Path(os.environ.get("AUTOSEARCH_DB_DIR", "./results/autosearch"))
PUBLISHED = {("eegencoder", "2a_ee"): 86.46}   # reference peeked numbers, for context


def _study_name(model, dataset, tag=""):
    # tag keeps a variant search (e.g. the augmentation sweep) in its OWN study, so
    # trials from different search spaces never mix inside one TPE model.
    return f"{model}_{dataset}_peek" + (f"_{tag}" if tag else "")


def _storage(model, dataset, tag=""):
    DB_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DB_DIR}/optuna_{_study_name(model, dataset, tag)}.db"


# ----------------------- peek-only search-space extensions ----------------------- #
# Kept HERE, not in the model's space(), so search.py (honest) and the shared model
# space stay byte-identical. Enabled per-run via --aug-search.
def _peek_extra_space(trial, entry):
    """Peek-only search dimensions layered on for --aug-search. Kept HERE, not in the
    model's space(), so search.py (honest) and the shared model space stay untouched.
    All are already read by run_subject/build, so no training-loop change:

      * aug_mult : Segmentation & Reconstruction strength (universal — engine-level).
                   0 = no-aug control; 1/2/3 expand the training set to ~1x/2x/3x with
                   synthetic within-class recombined trials (sr_augment, n_segments=8).
      * batch_size : smaller batches add implicit regularization on the 288 trials
                     (universal — training-loop level).
      * D : EEGNet depth multiplier -> F2 = F1*D spatial filters. MODEL-SPECIFIC: only
            added for models whose config actually uses D (e.g. eegencoder), so a
            filter-bank model's build doesn't get a dead search dimension. F1 in
            {8,16,24} x D in {2,3} keeps F2 divisible by trm_heads in {2,4}.
    """
    am = trial.suggest_categorical("aug_mult", [0.0, 1.0, 2.0, 3.0])
    extra = {"aug": am > 0, "aug_mult": am,
             "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64])}
    if "D" in entry.get("defaults", {}):
        extra["D"] = trial.suggest_categorical("D", [2, 3])
    return extra


def _enqueue_anchor(study, entry, aug_search):
    """Seed the search with the model's known-good default config so TPE starts from a
    strong anchor instead of cold. Only fires on a FRESH study (no trials yet), so
    re-running with --seed-default on a resumed study won't duplicate the anchors.

    Every default value lies inside the search-space distributions, so these enqueue
    cleanly; keys the objective never suggests (D, epochs, ...) are simply ignored.
    With --aug-search, the anchor is enqueued at each aug_mult in {0,1,2,3}, making
    trials 0-3 a controlled augmentation ablation on the known-good architecture.
    """
    if len(study.trials) > 0:
        print(f"[seed-default] study already has {len(study.trials)} trial(s) — "
              f"anchors skipped (only seed a fresh study).")
        return
    base = dict(entry["defaults"])
    levels = [0.0, 1.0, 2.0, 3.0] if aug_search else [None]
    for am in levels:
        params = dict(base)
        if am is not None:
            params["aug_mult"] = am
        study.enqueue_trial(params)
    tail = f" at aug_mult={levels}" if aug_search else ""
    print(f"[seed-default] enqueued {len(levels)} anchor trial(s) from defaults{tail}")


def evaluate_peek(model, dataset, cfg, subjects, seeds, epochs):
    """Full-train every subject and return mean PEEKED + mean FINAL test BAC.

    subjects=None -> all subjects of the dataset. Reuses diagnose_ee.run_subject
    with full_train=True so the training loop matches the literature protocol
    exactly (honest is nan under full-train and is ignored here).
    """
    entry = get_entry(model)
    if entry["kind"] != "torch":
        raise SystemExit(f"search_peek supports torch models only; '{model}' is {entry['kind']}")
    cfg = dict(cfg)
    cfg["epochs"] = epochs                      # authoritative: sets the peek horizon
    ids = datamod.subject_ids(dataset)
    if subjects:
        ids = [(s, sid) for (s, sid) in ids if s in subjects]

    peaks, finals, per_subject = [], [], {}
    for s, sid in ids:
        ps, fs = [], []
        for sd in seeds:
            _honest, peeked, final = run_subject(entry, dataset, s, cfg, sd, full_train=True)
            ps.append(peeked); fs.append(final)
        mp, mf = float(np.mean(ps)), float(np.mean(fs))
        per_subject[sid] = {"peeked": mp, "final": mf}
        peaks.append(mp); finals.append(mf)
    return {"mean_peeked": float(np.mean(peaks)),
            "mean_final": float(np.mean(finals)),
            "per_subject": per_subject}


def run_search(model, dataset, n_trials, subjects, seeds, epochs, overrides=None,
               aug_search=False, tag="", seed_default=False):
    overrides = overrides or {}
    entry = get_entry(model)
    study = optuna.create_study(
        direction="maximize", study_name=_study_name(model, dataset, tag),
        storage=_storage(model, dataset, tag), load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    if seed_default:
        _enqueue_anchor(study, entry, aug_search)

    def objective(trial):
        # defaults <- searched hyperparams <- aug knob <- run overrides
        cfg = {**entry["defaults"], **entry["space"](trial)}
        if aug_search:
            cfg.update(_peek_extra_space(trial, entry))
        cfg.update(overrides)
        try:
            res = evaluate_peek(model, dataset, cfg, subjects, tuple(seeds), epochs)
        except Exception as e:
            raise optuna.TrialPruned(str(e))
        # report BOTH: optimize peeked, keep final alongside for the gap.
        trial.set_user_attr("mean_final", res["mean_final"])
        trial.set_user_attr("per_subject", res["per_subject"])
        trial.set_user_attr("cfg", cfg)
        extra = (f"aug={cfg.get('aug')}({cfg.get('aug_mult')}) bs={cfg.get('batch_size')} "
                 f"D={cfg.get('D')}  " if aug_search else "")
        print(f"  [trial {trial.number}] {extra}peeked={res['mean_peeked']*100:.2f}%  "
              f"final={res['mean_final']*100:.2f}%", flush=True)
        return res["mean_peeked"]

    subj = subjects or [s for s, _ in datamod.subject_ids(dataset)]
    print(f"[peek-search] study={_study_name(model, dataset, tag)}  subjects={subj}  "
          f"seeds={seeds}  epochs={epochs}  aug_search={aug_search}  "
          f"running {n_trials} more trial(s)")
    if overrides:
        print(f"[peek-search] overrides: {overrides}")
    study.optimize(objective, n_trials=n_trials)

    b = study.best_trial
    print(f"\n[best] trial #{b.number}  mean_peeked={study.best_value*100:.2f}%  "
          f"mean_final={b.user_attrs.get('mean_final', float('nan'))*100:.2f}%")
    _print_reference(model, dataset, study.best_value)
    print("[best cfg]", json.dumps(b.user_attrs.get("cfg", {}), default=str))
    return study


def best_final(model, dataset, seeds, epochs, overrides=None, tag=""):
    """Re-run the study's best config across ALL subjects and report the headline
    peeked mean (plus final). Use more seeds here (e.g. 7 11) than during search."""
    overrides = overrides or {}
    study = optuna.load_study(study_name=_study_name(model, dataset, tag),
                              storage=_storage(model, dataset, tag))
    cfg = {**study.best_trial.user_attrs.get("cfg", {}), **overrides}
    print(f"[peek-best-final] best trial #{study.best_trial.number}, cfg={cfg}")
    print(f"[peek-best-final] re-running ALL subjects  seeds={seeds}  epochs={epochs}")
    res = evaluate_peek(model, dataset, cfg, None, tuple(seeds), epochs)
    print(f"\nMEAN peeked={res['mean_peeked']*100:.2f}%  final={res['mean_final']*100:.2f}%")
    print("per-subject peeked:",
          " ".join(f"{k}:{v['peeked']*100:.1f}" for k, v in res["per_subject"].items()))
    print("per-subject final :",
          " ".join(f"{k}:{v['final']*100:.1f}" for k, v in res["per_subject"].items()))
    _print_reference(model, dataset, res["mean_peeked"])
    return res


def show_status(model, dataset, top=None, tag=""):
    """Print the running best config + a ranked list of completed trials. No training."""
    try:
        study = optuna.load_study(study_name=_study_name(model, dataset, tag),
                                  storage=_storage(model, dataset, tag))
    except (KeyError, Exception) as e:
        print(f"[status] no study yet for {_study_name(model, dataset, tag)} ({e})")
        return
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    print(f"[status] {_study_name(model, dataset)}: "
          f"{len(completed)} completed, {len(pruned)} pruned, {len(study.trials)} total")
    if not completed:
        return
    b = study.best_trial
    print(f"[best] trial #{b.number}  peeked={b.value*100:.2f}%  "
          f"final={b.user_attrs.get('mean_final', float('nan'))*100:.2f}%")
    _print_reference(model, dataset, b.value)
    print(f"[best cfg] {json.dumps(b.user_attrs.get('cfg', {}), default=str)}")

    ranked = sorted(completed, key=lambda t: t.value, reverse=True)
    n = top or len(ranked)
    print(f"\n{'rank':>4} {'trial':>6} {'peeked':>9} {'final':>9}")
    for i, t in enumerate(ranked[:n], 1):
        f = t.user_attrs.get("mean_final", float("nan"))
        print(f"{i:>4} {t.number:>6} {t.value*100:>8.2f}% {f*100:>8.2f}%")


def _print_reference(model, dataset, peeked):
    ref = PUBLISHED.get((model, dataset))
    if ref is None:
        return
    delta = peeked * 100 - ref
    verb = "BEATS" if delta > 0 else "below"
    print(f"[reference] published peeked = {ref:.2f}%  |  ours = {peeked*100:.2f}%  "
          f"({verb} by {abs(delta):.2f} pts)")


def main():
    ap = argparse.ArgumentParser(
        description="Peeking hyperparameter search: Optuna selects on max-over-epochs "
                    "TEST BAC under the full-train literature protocol.")
    ap.add_argument("--model", default="eegencoder")
    ap.add_argument("--dataset", default="2a_ee")
    ap.add_argument("--n-trials", type=int, default=10,
                    help="how many MORE trials to run this invocation (resumable)")
    ap.add_argument("--subjects", type=int, nargs="*", default=None,
                    help="default: ALL subjects (Nick's choice: all 9 every trial)")
    ap.add_argument("--seeds", type=int, nargs="*", default=[7],
                    help="seed 7 during search; pass '7 11' for --best-final")
    ap.add_argument("--epochs", type=int, default=500,
                    help="peek horizon; keep at the paper's length (500 for EEGEncoder)")
    ap.add_argument("--override", nargs="*", default=[],
                    help="KEY=VALUE cfg patches, JSON-parsed (e.g. aug=false batch_size=32)")
    ap.add_argument("--aug-search", action="store_true",
                    help="layer a Segmentation&Reconstruction knob (aug_mult in {0,1,2,3}) "
                         "into the search; runs in a SEPARATE study tagged '_aug' so the "
                         "base peek study is untouched")
    ap.add_argument("--tag", default=None,
                    help="study/DB suffix (advanced); defaults to 'aug' when --aug-search")
    ap.add_argument("--seed-default", action="store_true",
                    help="on a fresh study, enqueue the model's known-good default config "
                         "as trial 0 (with --aug-search, at every aug_mult in {0,1,2,3}) so "
                         "TPE starts from a strong anchor instead of cold")
    ap.add_argument("--status", action="store_true",
                    help="print running best + ranked completed trials, no training")
    ap.add_argument("--top", type=int, default=None, help="limit --status to top N trials")
    ap.add_argument("--best-final", action="store_true",
                    help="skip search; re-run stored best cfg on ALL subjects")
    args = ap.parse_args()

    overrides = _parse_overrides(args.override)
    tag = args.tag if args.tag is not None else ("aug" if args.aug_search else "")
    if args.status:
        show_status(args.model, args.dataset, args.top, tag)
    elif args.best_final:
        best_final(args.model, args.dataset, args.seeds, args.epochs, overrides, tag)
    else:
        run_search(args.model, args.dataset, args.n_trials, args.subjects,
                   args.seeds, args.epochs, overrides, aug_search=args.aug_search,
                   tag=tag, seed_default=args.seed_default)


if __name__ == "__main__":
    main()
