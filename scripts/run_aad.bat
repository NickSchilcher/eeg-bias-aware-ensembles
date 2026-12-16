@echo off
REM AaD on the 4 cross-subject source models at lr 1e-3 and 3e-3 (lr chosen leave-one-fold-out afterwards,
REM like SHOT). Same steps as the SHOT sweep. 2 lr x 4 checkpoints = 8 runs. Skips existing outputs.
REM Smoke test first (~1 min):  python -m autosearch.loso_aad --load-ckpt tent_ckpts.pt --subjects 2 5 --steps 0 1
setlocal enabledelayedexpansion
cd /d "%~dp0.."
if not exist outputs mkdir outputs
for %%C in (tent_ckpts tent_ckpts_s11 tent_ckpts_sam tent_ckpts_sam_s11) do (
  for %%L in (1e-3 3e-3) do (
    set OUT=outputs\ens_aad_%%C_lr%%L.npz
    if exist !OUT! (echo [skip] !OUT! exists) else (
      echo === AaD %%C  lr=%%L ===
      python -m autosearch.loso_aad --load-ckpt checkpoints\%%C.pt --steps 0 3 5 10 --lr %%L --save-probs !OUT!
    )
  )
)
echo DONE
