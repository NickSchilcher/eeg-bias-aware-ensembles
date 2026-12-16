@echo off
REM SHOT learning-rate x beta sweep over the 4 cross-subject source models.
REM 3 lr x 3 beta x 4 checkpoints = 36 runs, ~5 min each (~3 h total).
REM Safe to re-run: any output that already exists is skipped, so it resumes after a stop.
REM Nothing existing is overwritten.
setlocal enabledelayedexpansion
cd /d "%~dp0.."
if not exist outputs mkdir outputs
for %%C in (tent_ckpts tent_ckpts_s11 tent_ckpts_sam tent_ckpts_sam_s11) do (
  for %%L in (3e-4 1e-3 3e-3) do (
    for %%B in (0 0.3 0.6) do (
      set OUT=outputs\ens_shot_hp_%%C_lr%%L_b%%B.npz
      if exist !OUT! (
        echo [skip] !OUT! exists
      ) else (
        echo === %%C  lr=%%L  beta=%%B ===
        python -m autosearch.loso_shot --load-ckpt checkpoints\%%C.pt --steps 0 3 5 10 --lr %%L --beta %%B --save-probs !OUT!
      )
    )
  )
)
echo DONE
