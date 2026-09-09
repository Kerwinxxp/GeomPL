@echo off
REM YFCC cached mPL/Shapley analysis: dedup, exact Shapley/SII, overview and cases.
REM Partial lattices are allowed; only complete per-image games support attribution.
REM SWEEP/LATTICE/CUES/SRC/OUT/FIG/LOG/PY can be overridden before calling.
REM Existing sweep mPL values retain their city-pair mean definition and geometry.
setlocal enabledelayedexpansion
set "PILOT=%~dp0"
set "PILOTD=%PILOT:~0,-1%"
pushd "%~dp0..\.."

if not defined PY set "PY=python"
set "PYTHONIOENCODING=utf-8"

REM ---- inputs (all git-ignored, under data\yfcc4k\) ----
if not defined SWEEP   set "SWEEP=data\yfcc4k\sweep_yfcc20.json"
if not defined LATTICE set "LATTICE=data\yfcc4k\lattice_yfcc20.json"
if not defined CUES    set "CUES=data\yfcc4k\results_sam3"
if not defined SRC     set "SRC=data\yfcc4k\subset_yfcc20.jsonl"

REM ---- outputs ----
if not defined OUT       set "OUT=%PILOT%results"
if not defined FIG       set "FIG=%PILOT%figures"
if not defined LOG       set "LOG=%PILOT%logs"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%FIG%" mkdir "%FIG%"
if not exist "%LOG%" mkdir "%LOG%"

set "GROUPS=%OUT%\cue_dedup_groups_yfcc20.json"
set "SHAP=%OUT%\shapley_v3_yfcc20.json"
set /a FAILED=0

echo ===== yfcc4k_v1 post-lattice chain, %date% %time% =====
echo      sweep=%SWEEP%  lattice=%LATTICE%
echo      results -^> %OUT%
echo.

REM ---- 0) is the lattice finished?  a partial one is tolerated: every step below skips
REM         the images whose 2^m lattice is not filled in, it does not crash.  The
REM         DoxBench checker is dataset-agnostic (two positional paths), so it is reused.
echo [0] lattice completeness
if exist "%SWEEP%" (
    %PY% experiments\doxbench_pilot20_v1\check_lattice.py "%SWEEP%" "%LATTICE%"
    if errorlevel 1 echo     [warn] lattice still partial -- incomplete images will be SKIPPED
) else (
    echo     [skip] %SWEEP% does not exist yet -- the GPU sweep has not landed
)

REM ---- a) geometric de-duplication of the cue list (does NOT need the lattice) ----
echo [a] dedup_cues
if exist "%SWEEP%" (
    %PY% -m belief_elicit.dedup_cues ^
        --src %CUES% ^
        --sweep "%SWEEP%" ^
        --out "%GROUPS%" > "%LOG%\a_dedup.log" 2>&1
    if errorlevel 1 ( set /a FAILED+=1 & echo     [warn] dedup_cues FAILED -- see %LOG%\a_dedup.log )
) else ( set /a FAILED+=1 & echo     [error] no sweep )

REM ---- b) exact Shapley + SII over the complete lattice ----
REM  'none' for the three arms: YFCC4k has no LaMa cache and no equal-area gray control,
REM  so the im2gps3k files must not be opened at all (resolvability fields stay null).
echo [b] shapley_v3
if exist "%GROUPS%" (
    %PY% -m belief_elicit.shapley_v3 ^
        --groups "%GROUPS%" ^
        --sweep "%SWEEP%" ^
        --lattice "%LATTICE%" ^
        --inpaint none --inpaint-controls none --controls none ^
        --out "%SHAP%" > "%LOG%\b_shapley.log" 2>&1
    if errorlevel 1 ( set /a FAILED+=1 & echo     [warn] shapley_v3 FAILED -- see %LOG%\b_shapley.log )
) else ( set /a FAILED+=1 & echo     [error] no dedup groups )

REM ---- e) overview figure (no control arm on YFCC4k -> resolvability panel omitted) ----
echo [e] overview figure
if exist "%SHAP%" (
    %PY% -m belief_elicit.plot_overview ^
        --shapley "%SHAP%" ^
        --controls none ^
        --out "%FIG%\overview_yfcc20.png" > "%LOG%\e_overview.log" 2>&1
    if errorlevel 1 ( set /a FAILED+=1 & echo     [warn] plot_overview FAILED -- see %LOG%\e_overview.log )
) else ( set /a FAILED+=1 & echo     [error] no shapley file )

REM ---- f) case studies.  No --anon: public CC imagery, city-level labels.  The two ids
REM         come from pick_cases.py (largest v(N); strongest negative SII, else the next
REM         m>=3 image), so a partial lattice simply moves the picks instead of breaking.
echo [f] case studies
set "CASES="
if exist "%SHAP%" for /f "usebackq delims=" %%i in (`%PY% "%PILOT%pick_cases.py" "%SHAP%"`) do set "CASES=%%i"
if defined CASES (
    echo     cases: !CASES!
    %PY% -m belief_elicit.plot_case_study !CASES! ^
        --shapley "%SHAP%" ^
        --cue-dir %CUES% ^
        --src %SRC% ^
        --outdir "%FIG%" > "%LOG%\f_case.log" 2>&1
    if errorlevel 1 ( set /a FAILED+=1 & echo     [warn] plot_case_study FAILED -- see %LOG%\f_case.log )
) else ( echo     [skip] no usable shapley row to pick a case from )

echo.
if !FAILED! GTR 0 (
    echo ===== finished with !FAILED! failed step^(s^) -- see the logs in %LOG% =====
) else (
    echo ===== all steps finished =====
)
echo   results  %OUT%
echo   figures  %FIG%
echo   logs     %LOG%
popd
endlocal & exit /b %FAILED%
