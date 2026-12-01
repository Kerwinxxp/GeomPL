#!/bin/bash
# Gap filling, second level: render the sub-block contexts, score them with GeoCLIP, analyse, plot.
cd "$(dirname "$0")"
PY=~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe
LOG=D:/GeoBayes_runs/cue_scale_pilot_20261005
$PY render_gapfill2.py > $LOG/render_gap2.log 2>&1 || { echo "render_gap2 failed"; exit 1; }
$PY score.py --model geoclip --set gap2 > $LOG/score_gap2.log 2>&1 || { echo "score_gap2 failed"; exit 1; }
$PY analyze_gapfill2.py > $LOG/analyze_gap2.log 2>&1 || { echo "analyze_gapfill2 failed"; exit 1; }
$PY plot_gapfill.py > $LOG/plot_gap2.log 2>&1 || { echo "plot_gapfill failed"; exit 1; }
echo "chain finished"
