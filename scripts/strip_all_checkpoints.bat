@echo off
REM Strip the embedded EEG from the paper's checkpoints into checkpoints\ (originals untouched).
REM Usage, from the repository root:   scripts\strip_all_checkpoints.bat C:\path\to\desktop_handoff
REM Needs data\prepared\data_final first (python data\download_bciciv2a.py && python data\prepare_data.py).
setlocal
if "%~1"=="" (echo usage: scripts\strip_all_checkpoints.bat ORIGINAL_CHECKPOINT_FOLDER & exit /b 1)
cd /d "%~dp0.."
set SRC=%~1
for %%C in (tent_ckpts tent_ckpts_s11 tent_ckpts_sam tent_ckpts_sam_s11) do (
  if exist checkpoints\%%C.pt (echo [skip] checkpoints\%%C.pt already stripped) else (
    python scripts\strip_checkpoint_data.py "%SRC%\%%C.pt" checkpoints\%%C.pt --dataset 2a_ee_loso8_ea || exit /b 1
  )
)
for %%C in (ws_erm_eegencoder_s7 ws_sam_eegencoder_s7 ws_smoke_noaug_eegencoder_s7) do (
  if exist checkpoints\%%C.pt (echo [skip] checkpoints\%%C.pt already stripped) else (
    python scripts\strip_checkpoint_data.py "%SRC%\%%C.pt" checkpoints\%%C.pt --dataset 2a_ee || exit /b 1
  )
)
echo DONE
