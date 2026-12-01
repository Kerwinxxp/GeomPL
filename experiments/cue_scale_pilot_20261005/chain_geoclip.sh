#!/bin/bash
# GeoCLIP-only run on all eligible images: render (resumes), score, analyse.
cd "$(dirname "$0")"
PY=~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe
LOG=D:/GeoBayes_runs/cue_scale_pilot_20261005
$PY render_removals.py > $LOG/render48.log 2>&1 || { echo render failed; exit 1; }
$PY score.py --model geoclip --set pilot > $LOG/score_geoclip48.log 2>&1 || { echo score failed; exit 1; }
$PY analyze.py > $LOG/analyze48.log 2>&1 || { echo analyze failed; exit 1; }
echo chain finished
