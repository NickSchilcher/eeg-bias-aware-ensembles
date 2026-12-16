@echo off
setlocal
REM ===================================================================
REM  Honest-vs-peeked diagnostics for every torch model. RESUMABLE.
REM
REM  Run it, walk away. Stop any time with Ctrl+C (answer Y to
REM  "Terminate batch job"). Run it AGAIN to pick up where you left off
REM  -- finished models are skipped, the interrupted one reruns clean.
REM
REM  How resume works: each model writes results\autosearch\diag\<name>.log,
REM  and only on SUCCESS a matching .done marker. A run interrupted midway
REM  leaves no .done, so next time it reruns (its .log is overwritten).
REM  To force a full redo, delete the diag\ folder.
REM
REM  Master log (all successful runs, concatenated in order):
REM      results\autosearch\diagnose_all.log
REM
REM  PART 1 = literature replication (--full-train): train on all 288
REM           session-T trials, monitor session E only. peeked = max over
REM           epochs = the number papers publish; final = last epoch. The
REM           gap is pure test-peek inflation.
REM  PART 2 = honest mode: train on 232 (20%% val holdout drives selection).
REM
REM  riemann is absent on purpose: sklearn, no epoch loop.
REM ===================================================================

call conda activate eegpt311
cd /d "%~dp0.."

set DIAG=results\autosearch\diag
set LOG=results\autosearch\diagnose_all.log
if not exist "%DIAG%" mkdir "%DIAG%"

echo Logging per-model to %DIAG%\  (master: %LOG%)
echo.

REM --- Part 1: LITERATURE replication (--full-train) -------------------
call :run "01" "10" "eegencoder LIT (500ep)" "01_eegencoder_lit" --model eegencoder --dataset 2a_ee --full-train --epochs 500 --seeds 7 11
call :run "02" "10" "atcnet LIT (300ep)"     "02_atcnet_lit"     --model atcnet --dataset 2a_ee --use-best --full-train --epochs 300 --seeds 7 11
call :run "03" "10" "conformer LIT (300ep)"  "03_conformer_lit"  --model conformer --dataset 2a_ee --use-best --full-train --epochs 300 --seeds 7 11
call :run "04" "10" "fbcnet LIT (300ep)"     "04_fbcnet_lit"     --model fbcnet --dataset 2a_fb --use-best --full-train --epochs 300 --seeds 7 11
call :run "05" "10" "fbmsnet LIT (300ep)"    "05_fbmsnet_lit"    --model fbmsnet --dataset 2a_fb --use-best --full-train --epochs 300 --seeds 7 11

REM --- Part 2: HONEST mode --------------------------------------------
call :run "06" "10" "eegencoder honest"      "06_eegencoder_hon" --model eegencoder --dataset 2a_ee --epochs 500 --seeds 7 11
call :run "07" "10" "atcnet honest"          "07_atcnet_hon"     --model atcnet --dataset 2a_ee --use-best --epochs 300 --seeds 7 11
call :run "08" "10" "conformer honest"       "08_conformer_hon"  --model conformer --dataset 2a_ee --use-best --epochs 300 --seeds 7 11
call :run "09" "10" "fbcnet honest"          "09_fbcnet_hon"     --model fbcnet --dataset 2a_fb --use-best --epochs 300 --seeds 7 11
call :run "10" "10" "fbmsnet honest"         "10_fbmsnet_hon"    --model fbmsnet --dataset 2a_fb --use-best --epochs 300 --seeds 7 11

echo.
echo ============================================
echo  All done (or already complete).
echo  Summary lines:
echo      findstr /C:"MEAN" %LOG%
echo ============================================
pause
goto :eof

REM ===================================================================
REM  :run  N  TOTAL  "label"  markername  <args to diagnose_ee...>
REM ===================================================================
:run
set N=%~1
set TOTAL=%~2
set LABEL=%~3
set NAME=%~4
shift & shift & shift & shift
if exist "%DIAG%\%NAME%.done" (
    echo [%N%/%TOTAL%] %LABEL% -- already done, skipping
    goto :eof
)
echo [%N%/%TOTAL%] %LABEL% -- running...
python -m autosearch.diagnose_ee %1 %2 %3 %4 %5 %6 %7 %8 %9 > "%DIAG%\%NAME%.log" 2>&1
if errorlevel 1 (
    echo     ^!^! FAILED ^(exit %errorlevel%^) -- see %DIAG%\%NAME%.log. Will retry on next run.
    goto :eof
)
echo. >> %LOG%
echo ===== %NAME% ===== >> %LOG%
type "%DIAG%\%NAME%.log" >> %LOG%
echo done> "%DIAG%\%NAME%.done"
echo     ok
goto :eof
