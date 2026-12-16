> **Note (code release).** This README documents the original architecture-search harness that
> `autosearch` grew out of. For reproducing the paper, follow the top-level `README.md` and run every
> command from the repository root (`python -m autosearch.<module>`).

# autosearch — automated architecture search for BCIC 2a/2b

A small harness that searches architectures + hyperparameters automatically and
logs everything to a leaderboard, so the "propose → train → read results →
refine" loop runs unattended on the desktop and can be reviewed afterwards.

## Why it's built this way

- **One data module, one train loop.** Adding an architecture = adding one file
  in `models/` + a registry line. No more copy-pasted scripts.
- **Honest model selection.** Every run holds out a validation set from *train
  only*; hyperparameters/architectures are chosen on **validation BAC**, and the
  **test set is evaluated once** for reporting. Without this, an automated search
  silently overfits the test set and the numbers are meaningless.
- **Resumable Bayesian search.** Optuna (TPE) adapts the next configs from
  results so far and stores trials in SQLite, so a scheduler can keep adding
  trials night after night.

## Protocols

| Dataset | Train | Test | Notes |
|---|---|---|---|
| `2a` | session T (288) | session E (288) | 22 ch, 4-class |
| `2b` | sessions 1–3 (~400) | sessions 4–5 (320) | official split, 3 ch, binary |
| `2b_1sess` | session 1 (120) | sessions 4–5 (320) | minimal-calibration variant |

Validation = a fixed 20% stratified hold-out from train (seeded, so trials are
comparable). If you re-export 2b with session 3 kept separate, switch to a
session-level val split in `datamod.py` for an even cleaner protocol.

## Install (in the eegpt env)

```
pip install optuna pyriemann scikit-learn
```
(torch, scipy, numpy are already present.)

## Run

Always run **from `downstream/`** as a module.

Single experiment (defaults for that model):
```
python -m autosearch.run_experiment --model riemann --dataset 2b
python -m autosearch.run_experiment --model atcnet  --dataset 2a --subjects 1 3 7 --seeds 7 11 13
```

Override any config key:
```
python -m autosearch.run_experiment --model riemann --dataset 2b \
       --override bands=fine clf=lda use_ea=false --final
```
`--final` refits on train+val before the (single) test report.

Hyperparameter / architecture search:
```
python -m autosearch.search --model atcnet --dataset 2a --n-trials 40 --subjects 2 4 8 --seeds 7 11
python -m autosearch.search --model atcnet --dataset 2a --best-final     # eval best on all 9 + test
```

Everything lands in `results/autosearch/`: per-run JSONs, the Optuna `.db` per
study, and the master `leaderboard.csv` (sorted by validation BAC).

## Automated nightly search

`nightly.py` runs one batch across all models (edit the `JOBS` list to taste):
```
python -m autosearch.nightly --trials 15
```
Register `run_nightly.bat` with Windows Task Scheduler (command in the .bat
header) to run it every night at 02:00. Each night adds trials to each study,
re-evaluates the best config on all subjects, and appends to the leaderboard.

Review loop: the `results/` folder syncs via OneDrive, so in a Cowork session I
can read `leaderboard.csv` + the study DBs, tell you what's winning, reshape the
search spaces, and queue the next batch.

## Models in the registry

| name | kind | notes |
|---|---|---|
| `riemann` | sklearn | filter-bank tangent space + LDA/LogReg. **Validated end-to-end.** |
| `atcnet` | torch | conv + sliding-window attention + TCN. Structure validated; smoke-test on GPU. |
| `eegnet` | torch | compact CNN baseline. |
| `conformer` | torch | EEG-Conformer (conv tokenizer + transformer). |
| `mamba` | torch | pure-torch selective-scan SSM (no `mamba-ssm`/CUDA-kernel needed). Slower; smoke-test first. |
| `eegpt` | torch | frozen EEGPT encoder + head (+ optional MSConvNet hybrid). Needs the checkpoint. |

## Smoke-test a torch model before searching

The torch models were written without a GPU available to me, so run a 1-subject /
short-epoch check first:
```
python -m autosearch.run_experiment --model atcnet --dataset 2a --subjects 1 \
       --override epochs=20
```

## Add a new architecture

Create `models/yourmodel.py` exposing `build(cfg, n_chans, n_classes, n_samples)`,
`space(trial)`, and an `ENTRY` dict (see `eegnet.py` for the simplest template),
then add one line to `registry.MODEL_MODULES`. It's immediately searchable.

## Caveats

- Optuna's SQLite store needs local-disk file locking. On the desktop's `C:\`
  it's fine; on a network/synced drive set `AUTOSEARCH_DB_DIR` to a local path.
- The generic engine trains the head with a frozen EEGPT encoder; L2-SP / full
  fine-tune modes would need a custom loss term added to the engine.
- `mamba`'s pure-torch scan is correctness-first, not speed-first.
