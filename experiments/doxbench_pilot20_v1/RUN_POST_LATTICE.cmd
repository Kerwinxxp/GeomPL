@echo off
REM DoxBench cached mPL/Shapley analysis. This runner does not launch GPU scoring.
REM Partial lattices are allowed; incomplete per-image games are skipped.
REM Derived images, addresses and cue names remain in the ignored local directories.
setlocal
set "PILOT=%~dp0"
pushd "%~dp0..\.."

if not defined PY set "PY=python"
set "PYTHONIOENCODING=utf-8"

REM ---- inputs (all git-ignored, under data\doxbench\) ----
set "SWEEP=data\doxbench\sweep_dox20.json"
set "LATTICE=data\doxbench\lattice_dox20.json"
set "CUES=data\doxbench\results_sam3"
set "SRC=data\doxbench\subset_dox20.jsonl"
REM images the case study is drawn for (must have a complete lattice)
set "CASES=dox_L2_199 dox_L3_284"

REM ---- outputs ----
set "OUT=%PILOT%results"
set "FIG=%PILOT%figures"
set "LOG=%PILOT%logs"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%FIG%" mkdir "%FIG%"
if not exist "%LOG%" mkdir "%LOG%"

set "GROUPS=%OUT%\cue_dedup_groups_dox20.json"
set "SHAP=%OUT%\shapley_v3_dox20.json"

REM ---- 0) is the lattice finished?  a partial one is tolerated: every step below
REM         skips the images whose 2^m lattice is not filled in, it does not crash.
echo [0] lattice completeness
%PY% experiments\doxbench_pilot20_v1\check_lattice.py "%SWEEP%" "%LATTICE%"
if errorlevel 1 echo     [warn] lattice still partial -- incomplete images will be SKIPPED

REM ---- a) geometric de-duplication of the cue list (does NOT need the lattice) ----
echo [a] dedup_cues
%PY% -m belief_elicit.dedup_cues ^
    --src %CUES% ^
    --sweep %SWEEP% ^
    --out "%GROUPS%" ^
    --no-names > "%LOG%\a_dedup.log" 2>&1
if errorlevel 1 goto :fail

REM ---- b) exact Shapley + SII over the complete lattice ----
REM  'none' for the three arms: DoxBench has no LaMa and no equal-area control run, so
REM  the im2gps3k files must not be opened at all (the resolvability fields stay null).
echo [b] shapley_v3
%PY% -m belief_elicit.shapley_v3 ^
    --groups "%GROUPS%" ^
    --sweep %SWEEP% ^
    --lattice %LATTICE% ^
    --inpaint none --inpaint-controls none --controls none ^
    --out "%SHAP%" > "%LOG%\b_shapley.log" 2>&1
if errorlevel 1 goto :fail

REM ---- e) overview figure (no control arm on DoxBench -> resolvability panel omitted) --
echo [e] overview figure
%PY% -m belief_elicit.plot_overview ^
    --shapley "%SHAP%" ^
    --controls none ^
    --out "%FIG%\overview_dox20.png" > "%LOG%\e_overview.log" 2>&1
if errorlevel 1 goto :fail

REM ---- f) case studies, anonymised (neutral title, category-only bar labels,
REM         address-free file name, person pixels blurred) ----
echo [f] case studies
%PY% -m belief_elicit.plot_case_study %CASES% ^
    --shapley "%SHAP%" ^
    --cue-dir %CUES% ^
    --src %SRC% ^
    --outdir "%FIG%" ^
    --anon --anon-prefix "DoxBench image" > "%LOG%\f_case.log" 2>&1
if errorlevel 1 goto :fail

echo.
echo done. results in %OUT%, figures in %FIG%, console logs in %LOG%
echo (all three are git-ignored -- they carry street addresses / private imagery)
popd
endlocal
exit /b 0

:fail
echo.
echo FAILED -- see the last log in %LOG%
popd
endlocal
exit /b 1
