@echo off
REM Extension of the SHOT sweep past its grid edge: beta=0, lr 6e-3 / 1e-2 / 2e-2, same steps as before.
REM 3 lr x 4 checkpoints = 12 runs (~1 h). Skips existing outputs; overwrites nothing.
setlocal enabledelayedexpansion
cd /d "%~dp0.."
if not exist outputs mkdir outputs
for %%C in (tent_ckpts tent_ckpts_s11 tent_ckpts_sam tent_ckpts_sam_s11) do (
  for %%L in (6e-3 1e-2 2e-2) do (
    set OUT=outputs\ens_shot_hp_%%C_lr%%L_b0.npz
    if exist !OUT! (echo [skip] !OUT! exists) else (
      echo === %%C  lr=%%L  beta=0 ===
      python -m autosearch.loso_shot --load-ckpt checkpoints\%%C.pt --steps 0 3 5 10 --lr %%L --beta 0 --save-probs !OUT!
    )
  )
)
echo DONE
