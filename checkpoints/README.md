# Checkpoints

Trained EEGEncoder weights for every source model used in the paper. They hold **weights only**: the
test trials that the original training scripts stored inside each checkpoint were removed with
`scripts/strip_checkpoint_data.py`, because BCI Competition IV 2a is licensed CC BY-ND 4.0. The
adaptation scripts rebuild the trials from `data/prepared/` (`autosearch/ckpt_data.py`), so prepare the
data first.

| File | Protocol | Model | Used for |
|---|---|---|---|
| `tent_ckpts.pt` | cross-subject (LOSO, EA on), 9 folds | ERM, seed 7 | Tables 6–9, Figures 3–5 |
| `tent_ckpts_s11.pt` | cross-subject, 9 folds | ERM, seed 11 | Tables 6–8 |
| `tent_ckpts_sam.pt` | cross-subject, 9 folds | SAM (ρ = 0.05), seed 7 | Tables 6–9 |
| `tent_ckpts_sam_s11.pt` | cross-subject, 9 folds | SAM, seed 11 | Tables 6–8 |
| `ws_erm_eegencoder_s7.pt` | within subject (T → E), 9 subjects | ERM, seed 7 | Table 9 |
| `ws_sam_eegencoder_s7.pt` | within subject, 9 subjects | SAM, seed 7 | Table 9 |
| `ws_smoke_noaug_eegencoder_s7.pt` | within subject, subjects 2 and 5 | ERM, seed 7, no augmentation | augmentation check (Section 4.10) |

Load with `torch.load(path, map_location="cpu", weights_only=False)`.
