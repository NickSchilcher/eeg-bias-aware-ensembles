# Deep Ensemble Learning with Bias-Aware Evaluation for EEG Motor-Imagery Decoding

Code, trained checkpoints and saved per-trial class probabilities for the paper by
Nicholas Schilcher, Majid Sarvi and Saeed Asadi Bagloee (The University of Melbourne), submitted to the
*Journal of Neural Engineering*.

The repository has two layers:

1. **Reproduce the reported numbers in seconds, CPU only.** Every accuracy in the results tables is
   computed from saved class probabilities (`caches/*.npz`). `analysis/reproduce_tables.py` recomputes
   Tables 3 and 5–9 from them with numpy alone and checks each value against the paper.
2. **Re-run the experiments** (GPU) from the BCI Competition IV 2a data, with the commands below.

## Repository layout

| Path | Contents |
|---|---|
| `autosearch/` | Models (EEGEncoder, FBCNet, ...), data loaders, training, ensembles, the 52-member pool and stackers, the cross-subject (LOSO) training and label-free adaptation scripts (AdaBN, T3A, Tent, SHOT, AaD, BN blending, TTA), SAM |
| `analysis/` | `reproduce_tables.py` (numpy only), `topk_valrank.py` and `robust_aug.py` (scikit-learn) |
| `figures/` | Figure scripts |
| `data/` | `download_bciciv2a.py`, `prepare_data.py`, `prepare_bandpass.py` |
| `caches/` | Saved per-trial class probabilities and labels for every run in the paper (~60 MB) |
| `checkpoints/` | Trained model weights (no EEG inside; see `checkpoints/README.md`) |
| `results/autosearch/` | Optuna studies holding the member configurations the ensembles load |
| `scripts/` | Windows batch files for the SHOT and AaD sweeps and the model diagnostics; checkpoint stripping |
| `outputs/` | Empty; re-runs write here so the published caches are never overwritten |

## Install

Python 3.11. CPU-only reproduction of the tables needs only `numpy`. For everything else:

```
conda env create -f environment.yml        # exact versions used for the paper
# or
pip install -r requirements.txt            # install the PyTorch build for your CUDA version first
```

Run every command from the repository root.

## 1. Reproduce the results tables (numpy only, no data download)

```
python -m analysis.reproduce_tables --check
```

This prints Tables 3, 5, 6, 7, 8 and 9 (and the AaD comparison of Section 4.9). It then compares
every printed value with the paper and ends with `ALL MATCH`. Use `--table 6` for a single table. To
score your own re-runs instead of the published caches, set `CACHE_DIR=outputs`.

| Paper | What | Command |
|---|---|---|
| Table 3 | Decomposition of the two-model peeking gap | `python -m analysis.reproduce_tables --table 3` |
| Table 4 | Combiners and learned stacking | see "Table 4" below |
| Table 5 | Subject-independent two-model ensemble | `... --table 5` |
| Table 6, Figure 3 | Label-free cross-subject ladder | `... --table 6` |
| Table 7 | Ensemble search and its selection inflation | `... --table 7` |
| Table 8 | SHOT learning rate and β; AaD | `... --table 8` |
| Table 9 | Small-shift control (within vs across subjects) | `... --table 9` |
| Tables 1, 2, 10 | Literature review | no code |

**Table 4 and Supplementary S3–S4** (scikit-learn and CatBoost). These scripts read and write in the
current folder, so run them in `outputs/` on copies of the caches; the published results stay untouched:

```
copy caches\stack_all.npz outputs\              & REM Linux/macOS: cp caches/stack_all.npz outputs/
copy caches\cheap_aug_classical.npz outputs\
copy caches\cheap_aug_net.npz outputs\
cd outputs
set PYTHONPATH=..                                         & REM Linux/macOS: export PYTHONPATH=..
python -m autosearch.cheap_models.robust                  # pool size, stackers, robustness -> robust_results.json
python -m autosearch.cheap_models.stack_honest --probs stack_all.npz   # validation-selected CatBoost stacker
python ../analysis/topk_valrank.py                        # members ranked on validation, top-k -> topk_valrank_results.json
python ../analysis/robust_aug.py                          # Supplementary S3 (augmented pool) -> aug_results.json
```

Each JSON can be compared with its published copy in `caches/`.

## 2. Data

BCI Competition IV dataset 2a (BNCI Horizon 2020, data set 001-2014) is licensed **CC BY-ND 4.0** and is
**not redistributed here**, not even inside the checkpoints. To download and prepare it:

```
python data/download_bciciv2a.py      # 18 .mat files -> data/raw/
python data/prepare_data.py           # -> data/prepared/data_final/A0{1..9}.npz
python data/prepare_bandpass.py       # optional, band-passed variant (data/prepared/data_bp/)
```

`prepare_data.py` follows the EEGEncoder / ATCNet loader: first 22 channels, 1.5–6 s after the cue
(1125 samples at 250 Hz), all trials kept, labels 0–3, and per-channel standardisation fitted on
session T only. The loaders read `data/prepared/` by default; `EE_DATA_DIR` and `BP_DATA_DIR` override it.

## 3. Re-running the experiments (GPU)

These are the commands that produced every cache in `caches/` (Windows `cmd` syntax; on Linux/macOS replace
the trailing `^` with `\`). Outputs go to `outputs/` so the published caches are never touched; the
checkpoints they write are full checkpoints (with test trials) and the adaptation scripts read either kind.
Times are for one RTX 5060 Ti. Source-training seeds are **7 and 11**. Every EEGEncoder run takes its
architecture from trial 40 of the Optuna study `eegencoder_2a_ee_peek_aug` and FBCNet from that study's best
trial (`--trials 40 -1`); these studies were scored on session E (see "Selection protocol" below).

### 3a. Within subject (train on session T, test on session E)

```
:: peeked and final-epoch probabilities, 2 models x seeds 7 and 11 -> ens_probs.npz  (Table 3 rows 1, 2, 6)
python -m autosearch.ensemble_peek --models eegencoder fbcnet --datasets 2a_ee 2a_fb ^
  --studies peek_aug peek_aug --trials 40 -1 --seeds 7 11 --epochs 500 --sweep 0.1 --save-probs outputs\ens_probs.npz

:: validation-selected epoch and weight, seeds 7 and 11 -> ens_honest_t40.npz  (Table 3 rows 3-5)
python -m autosearch.ensemble_honest --models eegencoder fbcnet --datasets 2a_ee 2a_fb ^
  --studies peek_aug peek_aug --trials 40 -1 --weights 0.6 0.4 --weight-on-val 0.05 ^
  --seeds 7 11 --epochs 500 --save-probs outputs\ens_honest_t40.npz

:: matched-seed ERM and SAM (seed 7), with EEGEncoder checkpoints  (Table 9 and Section 4.10; ~4.8 h and ~11 h)
python -m autosearch.ensemble_honest --models eegencoder fbcnet --datasets 2a_ee 2a_fb ^
  --studies peek_aug peek_aug --trials 40 -1 --weights 0.6 0.4 --weight-on-val 0.05 ^
  --seeds 7 --epochs 500 --save-probs outputs\ws_erm_s7.npz --save-ckpt outputs\ws_erm
python -m autosearch.ensemble_honest --models eegencoder fbcnet --datasets 2a_ee 2a_fb ^
  --studies peek_aug peek_aug --trials 40 -1 --weights 0.6 0.4 --weight-on-val 0.05 ^
  --seeds 7 --epochs 500 --sam-rho 0.05 --save-probs outputs\ws_sam_s7.npz --save-ckpt outputs\ws_sam

:: label-free adaptation across the session shift (Table 9, "Within" columns)
python -m autosearch.loso_shot --load-ckpt checkpoints\ws_erm_eegencoder_s7.pt --steps 0 1 3 5 10 20 30 50 --save-probs outputs\ws_shot_erm_s7.npz
python -m autosearch.loso_shot --load-ckpt checkpoints\ws_sam_eegencoder_s7.pt --steps 0 1 3 5 10 20 30 50 --save-probs outputs\ws_shot_sam_s7.npz

:: augmentation check: subjects 2 and 5 without augmentation (Section 4.10; ~1 h)
python -m autosearch.ensemble_honest --models eegencoder fbcnet --datasets 2a_ee 2a_fb ^
  --studies peek_aug peek_aug --trials 40 -1 --weights 0.6 0.4 --weight-on-val 0.05 ^
  --seeds 7 --epochs 500 --subjects 2 5 --aug-mult 0 --save-probs outputs\ws_smoke_noaug.npz --save-ckpt outputs\ws_smoke_noaug
python -m autosearch.loso_shot --load-ckpt checkpoints\ws_smoke_noaug_eegencoder_s7.pt --subjects 2 5 --steps 0 1
```

The batch size (16) and augmentation amount (×3) come from the Optuna configuration; `--aug-mult 0` overrides
the latter. Within subject, `--sam-rho` applies SAM to both members. `--save-ckpt PREFIX` writes
`PREFIX_eegencoder_s7.pt` (EEGEncoder only) after all subjects finish.

### 3b. The 52-member pool (Table 4)

```
:: 50 low-cost members in six batches (A, B, E, F on CPU; C, D on GPU)
python -m autosearch.cheap_models.runner --members mdm ts_lr ts_svm fgmdm fbriemann plv_lr --dataset 2a_ee --seeds 0 --save-probs outputs\cheap_batchA.npz
python -m autosearch.cheap_models.runner --members csp_lda csp_rf fbcsp_svm csp_early_nb bandpower_rf bandpower_lda ratio_gbt hjorth_rf --dataset 2a_ee --seeds 0 --save-probs outputs\cheap_batchB.npz
python -m autosearch.cheap_models.runner --members eegnet_c shallow_c bigru_c tcn_c --dataset 2a_ee --seeds 7 11 --epochs 200 --device cuda --save-probs outputs\cheap_batchC.npz
python -m autosearch.cheap_models.runner --members stft_c morlet_c --dataset 2a_ee --seeds 7 11 --epochs 150 --device cuda --save-probs outputs\cheap_batchD.npz
python -m autosearch.cheap_models.runner --members rocket_lr esn_lr acm_ts lwf_ts_lr spoc_lda cssp_lda car_bp_lda ar_lda complexity_rf hilbert_lda wavelet_svm graph_rf --dataset 2a_ee --seeds 0 --save-probs outputs\cheap_batchE.npz
python -m autosearch.cheap_models.runner --members csp_lda_mu csp_lda_beta csp_svm csp_rf_beta csp_lda_early csp_lda_late fbcsp_lda fbcsp_rf ts_lr_mu ts_lr_beta ts_knn ts_lr_motor mdm_logeuclid bandpower_svm bandpower_mlp bandpower_motor_rf hilbert_svm wavelet_rf --dataset 2a_ee --seeds 0 --save-probs outputs\cheap_batchF.npz

:: merge with the two heavy models (ens_honest_t40.npz, 3a) -> stack_all.npz
python -m autosearch.cheap_models.aggregate --caches outputs\cheap_batchA.npz outputs\cheap_batchB.npz outputs\cheap_batchC.npz ^
  outputs\cheap_batchD.npz outputs\cheap_batchE.npz outputs\cheap_batchF.npz outputs\ens_honest_t40.npz --out outputs\stack_all.npz
```

The stackers and the robustness analyses on top of it are in section 1 ("Table 4").

### 3c. Cross subject (leave-one-subject-out, no target labels)

```
:: two-model ensemble, EA on, seed 7 -> ens_loso_ea_fast.npz  (Table 5)
python -m autosearch.ensemble_honest --models eegencoder fbcnet --datasets 2a_ee_loso_ea 2a_fb_loso_ea ^
  --studies peek_aug peek_aug --trials 40 -1 --weights 0.6 0.4 --weight-on-val 0.05 --seeds 7 --epochs 120 ^
  --batch-size 128 --aug-mult 1 --save-probs outputs\ens_loso_ea_fast.npz

:: EEGEncoder trained on all eight source subjects: strict-inductive (no EA) and EA  (Table 6, first two rows)
python -m autosearch.loso8_eegencoder --epochs 120 --batch-size 128 --aug-mult 1 --seeds 7 --save-probs outputs\ens_loso8_noea_final.npz
python -m autosearch.loso8_eegencoder --ea --epochs 120 --batch-size 128 --aug-mult 1 --seeds 7 --save-probs outputs\ens_loso8_ea_final.npz

:: the four source models, with per-fold checkpoints (ERM ~1.8 h, SAM ~3.5 h each)
python -m autosearch.loso_tent --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 7  --tent-steps 0 1 5 10 --tent-lr 1e-3 --save-ckpt outputs\tent_ckpts.pt --save-probs outputs\ens_tent.npz
python -m autosearch.loso_tent --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 11 --tent-steps 0 5 --save-ckpt outputs\tent_ckpts_s11.pt --save-probs outputs\ens_tent_s11.npz
python -m autosearch.loso_sam  --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 7  --rho 0.05 --save-ckpt outputs\tent_ckpts_sam.pt
python -m autosearch.loso_sam  --ea --epochs 120 --batch-size 128 --aug-mult 1 --seed 11 --rho 0.05 --save-ckpt outputs\tent_ckpts_sam_s11.pt

:: label-free adaptation from each checkpoint (no retraining); repeat for tent_ckpts_s11, tent_ckpts_sam, tent_ckpts_sam_s11
python -m autosearch.loso_tta_bundle --load-ckpt checkpoints\tent_ckpts.pt --save-probs outputs\ens_tta_bundle.npz
python -m autosearch.loso_shot --load-ckpt checkpoints\tent_ckpts.pt --steps 0 1 3 5 10 20 30 50 --save-probs outputs\ens_shot_steps.npz
```

Output names used in `caches/` for the other three checkpoints: `ens_tta_bundle_s11 / _sam / _sam_s11` and
`ens_shot_steps_s11`, `ens_shot_sam_steps`, `ens_shot_sam_s11`. Tables 6 and 7 use the step caches.

```
:: SHOT learning rate x beta (36 runs, ~3 h), its extension (12 runs, ~1 h), and AaD (8 runs)  (Table 8)
scripts\run_shot_hp_sweep.bat
scripts\run_shot_lr_ext.bat
scripts\run_aad.bat
```

`--save-probs` refuses to overwrite an existing file in most scripts; `loso_shot` and `loso_tta_bundle`
check only when saving, so always give a new name.

## Figures

| Paper | Command |
|---|---|
| Figure 2 (subject outlierness vs transfer) | `cd caches` then `python ../figures/diagnose_subjects.py --acc-cache ens_loso8_ea_final.npz --member eegencoder --which final --fig figure2.png` (needs the prepared data) |
| Supplementary Figure S3 (stack accuracy vs pool size) | `cd caches` then `python ../figures/figS3_valrank.py` |
| Tent adaptation curves (Section 4.7) | `cd caches` then `python ../figures/plot_tent.py ens_tent.npz ens_tent_s11.npz` |

## Selection protocol and disclosures

- **Terminology.** The paper's *validation-selected* (within subject) and *LOFO-selected* (cross
  subject) results appear in the code and caches as `honest` / `val`. *Peeked* results, which choose
  on the scored session and are reported only as upper bounds, appear as `peek`. `final` is the last
  training epoch, with no selection.
- **Leave-one-fold-out.** Every cross-subject adaptation setting (steps, learning rate, β, ensemble
  combination) is chosen on the other eight folds (`analysis/common.py: lofo`).
- **Inherited configuration.** The member configurations come from Optuna searches scored on session E
  (`results/autosearch/optuna_*_peek_aug.db`). That configuration choice was never re-done on
  validation, so every within-subject number keeps this residual peek, as the paper states.
- **Grids extended after seeing results.** The SHOT step grid (to 50) and learning-rate grid (to 2e-2)
  were both extended after a first grid selected its edge. `--table 6` prints the four-model result on
  the first grid (79.17) next to the extended one (80.52).
- **Seeds and noise.** Seed-to-seed spread is about 1.5–2 BAC points. SHOT and AaD adaptation are not
  seeded: re-running reproduces the saved results only to within about 0.6 points.

## Not included

- The dataset (see above).
- Figure 1, which is a diagram rather than a plot.

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the dataset:
Brunner C, Leeb R, Müller-Putz G R, Schlögl A and Pfurtscheller G 2008 *BCI Competition 2008 – Graz
data set A* (Graz University of Technology).

## Licence

Code: MIT (see `LICENSE`). Dataset: CC BY-ND 4.0, by its owners.
