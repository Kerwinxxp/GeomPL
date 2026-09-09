@echo off
REM ===================================================================================
REM  yfcc4k_v1 -- the 100-image extension of the 20-image pilot.
REM
REM  It EXTENDS the pilot; it does not repeat it.  Same frozen pool
REM  (data\yfcc4k\subset_yfcc200.jsonl, seed 42), same frozen gallery
REM  (gallery_yfcc.json, 179 labels), same cue records, same geometry (--merge-km 2.0),
REM  same prior.  The 20 pilot images are the first 20 rows of the 100-image manifest
REM  (byte-identical lines -- step 1 asserts it), so every scoring the pilot already paid
REM  for is reused.
REM
REM  HOW THE REUSE ACTUALLY WORKS  (this is the whole design of the script)
REM    * `run_georanker_sweep` resumes from its own --out: it loads whatever records are
REM      already in that file, re-validates each one's cue-record sha256, and skips those
REM      image_ids (run_georanker_sweep.py:150-161).  So the sweep is seeded by *copying*
REM      sweep_yfcc20.json to sweep_yfcc100.json before launching it -- the 18 scored
REM      images are then simply "already done".
REM    * `run_georanker_lattice` resumes the same way, per image AND per subset: it keeps
REM      the combos already in --out and only scores the missing ones
REM      (run_georanker_lattice.py:102-151).  So lattice_yfcc20.json is copied to
REM      lattice_yfcc100.json for the same reason.
REM    * `--posterior-from` is NOT used.  It would reuse only the clean posterior (saving
REM      1 of the m+2 scorings per image) and would still re-score every masked view; the
REM      copy-then-resume path skips those images entirely.  It is the right flag for a
REM      *different* gallery or cue vocabulary over the same images, which is not this.
REM    * `run_extract_sam3` skips any image whose <image_id>.json already exists in
REM      --outdir (run_extract_sam3.py:158-164, printed as `cached`), so extraction is
REM      run over the 100-image manifest and only the 80 new images cost a GPT-4o call.
REM
REM  Verified before launch (CPU dry-runs, no model loaded -- both runners return from
REM  --dry-run before importing georanker_belief):
REM      sweep   --src subset_yfcc100.jsonl --out <copy of sweep_yfcc20.json>
REM              -> "resume: 18 already, skipping them", the 2 no-maskable-cue images
REM                 skipped, the 80 new ones skipped as "no cue record" (they get one in
REM                 step 2)
REM      lattice --sweep <that copy> -> 56 scorings for the pilot's 9 m>=3 images, which
REM              is exactly what lattice_yfcc20.json already holds
REM
REM  BUDGET.  Measured on the pilot: 76 s/scoring on this 179-label gallery.  At 75 s,
REM  and scaling the pilot's own m distribution (m=1:6, m=2:3, m=3:7, m=4:1, m=5:1 over
REM  18 scored images) to the ~72 new images expected to carry a maskable cue:
REM      new sweep    Sum(m+2)        ~ 310 scorings   ~ 6.5 h
REM      new lattice  Sum(2^m-m-2)    ~ 225 scorings   ~ 4.7 h
REM      total                        ~ 535 scorings   ~ 11 h   (budget 10-13 h)
REM  Plus ~1-2 h of GPT-4o + SAM 3 for the 80 new cue extractions in step 2, which is
REM  API-latency-bound, not GPU-bound.
REM
REM  Nothing here writes to sweep_yfcc20.json or lattice_yfcc20.json.  The pilot's files
REM  are read once, copied, and then left alone.
REM ===================================================================================
setlocal
set "PILOT=%~dp0"
pushd "%~dp0..\.."

if not defined PYTHONIOENCODING set "PYTHONIOENCODING=utf-8"
if not defined PYTHONUNBUFFERED set "PYTHONUNBUFFERED=1"
if not defined HF_HUB_OFFLINE set "HF_HUB_OFFLINE=1"
if not defined TRANSFORMERS_OFFLINE set "TRANSFORMERS_OFFLINE=1"

set "PY=python"
set "PYGR=belief_elicit\.venv_gr\Scripts\python.exe"
set "PYCUE=cue_extract\.venv\Scripts\python.exe"

set "DATA=data\yfcc4k"
set "SRC100=%DATA%\subset_yfcc100.jsonl"
set "CUES=%DATA%\results_sam3"
set "FIGS=%DATA%\figures_sam3"
set "GALLERY=%DATA%\gallery_yfcc.json"
set "SWEEP20=%DATA%\sweep_yfcc20.json"
set "LAT20=%DATA%\lattice_yfcc20.json"
set "SWEEP100=%DATA%\sweep_yfcc100.json"
set "LAT100=%DATA%\lattice_yfcc100.json"
set "MERGE=2.0"

echo ===== STAGE yfcc100 start %date% %time% =====
if not defined OPENAI_API_KEY echo [WARN] OPENAI_API_KEY is not set -- step 2 cannot name cues on the 80 new images and every later stage will find nothing new to score.

REM ---- 1) carve the 100-image run manifest out of the frozen pool ------------------
REM  Rewrites subset_yfcc200.jsonl in place with the same gt_label values it already has
REM  (idempotent, md5-verified), then takes the first 100 eligible rows in seeded order.
REM  All 200 pool images are eligible, so the 20 are a strict prefix of the 100 -- the
REM  check below is the assertion, not the assumption.
echo ===== STAGE yfcc100 manifest %date% %time% =====
%PY% experiments\yfcc4k_v1\fill_gt_labels.py --emit 100:%SRC100%
if errorlevel 1 goto :fail
%PY% -c "import json,sys;a=[l for l in open('data/yfcc4k/subset_yfcc20.jsonl',encoding='utf-8') if l.strip()];b=[l for l in open('data/yfcc4k/subset_yfcc100.jsonl',encoding='utf-8') if l.strip()];ok=b[:len(a)]==a;print('prefix check:',('OK' if ok else 'FAILED'),len(a),'of',len(b),'rows');sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo [FATAL] the 20-image manifest is NOT a prefix of the 100-image one -- the two runs
    echo         would not be nested and the pilot's scorings could not be reused.  Stopping.
    popd
    endlocal
    exit /b 1
)

REM ---- 2) cue extraction for the 80 NEW images -------------------------------------
REM  Run over the full 100-image manifest: run_extract_sam3 skips (prints `cached`) every
REM  image whose result JSON is already in --outdir, so the pilot's 20 records are read,
REM  not rewritten -- which matters, because the sweep validates their sha256 when it
REM  resumes.  HF_HUB_OFFLINE is lifted for this step only: the GPU stages are the ones
REM  pinned offline, and cue extraction was originally run with hub access (RUN.md #4).
REM  If SAM 3 resolves its checkpoint from the local cache anyway, this changes nothing.
echo ===== STAGE yfcc100 cue extraction %date% %time% =====
set "HF_HUB_OFFLINE=0"
%PYCUE% -m cue_extract.run_extract_sam3 ^
    --src %SRC100% ^
    --thresh 0.5 ^
    --outdir %CUES% ^
    --figdir %FIGS%
if errorlevel 1 goto :fail
set "HF_HUB_OFFLINE=1"

REM ---- 3) sweep, seeded from the pilot ----------------------------------------------
echo ===== STAGE yfcc100 sweep %date% %time% =====
if not exist "%SWEEP100%" (
    if exist "%SWEEP20%" (
        copy /y "%SWEEP20%" "%SWEEP100%" >nul
        echo seeded %SWEEP100% from %SWEEP20% -- those images will be skipped as already done
    ) else (
        echo [warn] %SWEEP20% not found -- the sweep will score all 100 images from scratch
    )
) else (
    echo %SWEEP100% already exists -- resuming from it
)
%PYGR% -m belief_elicit.run_georanker_sweep ^
    --src %SRC100% ^
    --cue-dir %CUES% ^
    --gallery %GALLERY% ^
    --merge-km %MERGE% ^
    --out %SWEEP100% ^
    --dry-run
if errorlevel 1 goto :fail
%PYGR% -m belief_elicit.run_georanker_sweep ^
    --src %SRC100% ^
    --cue-dir %CUES% ^
    --gallery %GALLERY% ^
    --merge-km %MERGE% ^
    --out %SWEEP100%
if errorlevel 1 goto :fail

REM ---- 4) lattice, seeded from the pilot --------------------------------------------
echo ===== STAGE yfcc100 lattice %date% %time% =====
if not exist "%LAT100%" (
    if exist "%LAT20%" (
        copy /y "%LAT20%" "%LAT100%" >nul
        echo seeded %LAT100% from %LAT20% -- those combos will be skipped as already done
    ) else (
        echo [warn] %LAT20% not found -- the lattice will be scored from scratch
    )
) else (
    echo %LAT100% already exists -- resuming from it
)
%PYGR% -m belief_elicit.run_georanker_lattice ^
    --src %SRC100% ^
    --cue-dir %CUES% ^
    --gallery %GALLERY% ^
    --merge-km %MERGE% ^
    --sweep %SWEEP100% ^
    --out %LAT100% ^
    --dry-run
if errorlevel 1 goto :fail
%PYGR% -m belief_elicit.run_georanker_lattice ^
    --src %SRC100% ^
    --cue-dir %CUES% ^
    --gallery %GALLERY% ^
    --merge-km %MERGE% ^
    --sweep %SWEEP100% ^
    --out %LAT100%
if errorlevel 1 goto :fail

echo ===== ALL DONE %date% %time% =====
echo.
echo Next: the CPU analysis chain. RUN_POST_LATTICE.cmd names its outputs *_yfcc20,
echo so point the output vars at a fresh directory before
echo re-running it on the 100, or it will overwrite the pilot's read-out:
echo   set SWEEP=data\yfcc4k\sweep_yfcc100.json
echo   set LATTICE=data\yfcc4k\lattice_yfcc100.json
echo   set SRC=data\yfcc4k\subset_yfcc100.jsonl
echo   set OUT=experiments\yfcc4k_v1\results100 ^& set FIG=experiments\yfcc4k_v1\figures100
echo   set LOG=experiments\yfcc4k_v1\logs100
echo   experiments\yfcc4k_v1\RUN_POST_LATTICE.cmd
popd
endlocal
exit /b 0

:fail
echo.
echo FAILED -- the preceding stage returned an error; later stages were not launched.
popd
endlocal
exit /b 1
