#!/bin/bash
# Gap filling: render the 7-player coalitions, score them with GeoCLIP, analyse.
cd "$(dirname "$0")"
PY=~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe
LOG=D:/GeoBayes_runs/cue_scale_pilot_20261005
$PY render_gapfill.py > $LOG/render_gap.log 2>&1 || { echo "render_gap failed"; exit 1; }
$PY score.py --model geoclip --set gap > $LOG/score_gap.log 2>&1 || { echo "score_gap failed"; exit 1; }
$PY analyze_gapfill.py > $LOG/analyze_gap.log 2>&1 || { echo "analyze_gapfill failed"; exit 1; }
$PY plot_gapfill.py > $LOG/plot_gap.log 2>&1 || { echo "plot_gapfill failed"; exit 1; }
echo "chain finished"
