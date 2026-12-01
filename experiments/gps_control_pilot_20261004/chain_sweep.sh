#!/bin/bash
# Epsilon sweep: render all 150 releases per image (2 arms), score with GeoCLIP, analyse, then GeoRanker.
cd "$(dirname "$0")"
PY=~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe
R=D:/GeoBayes_runs/gps_control_pilot_20261004
$PY render_sweep.py > $R/sweep_render.log 2>&1 || { echo "render failed"; exit 1; }
echo "render done"
$PY score.py --model geoclip --stage sweep > $R/sweep_score_geoclip.log 2>&1 || { echo "geoclip failed"; exit 1; }
echo "geoclip done"
$PY analyze_sweep.py geoclip > $R/sweep_analyze_geoclip.log 2>&1 || echo "analyze geoclip failed"
$PY score.py --model georanker --stage sweep > $R/sweep_score_georanker.log 2>&1 || { echo "georanker failed"; exit 1; }
echo "georanker done"
$PY analyze_sweep.py geoclip georanker > $R/sweep_analyze.log 2>&1 || echo "analyze failed"
echo "chain finished"
