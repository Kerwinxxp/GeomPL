#!/bin/bash
# Step 3: protect the cue table's regions (decoy place + redraw), score with GeoCLIP, analyse.
cd "$(dirname "$0")"
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011
export PYTHONIOENCODING=utf-8
$PY protect_render.py > $LOG/protect_render.log 2>&1 || { echo "render failed" >> $LOG/protect_chain.log; exit 1; }
$PY protect_score.py > $LOG/protect_score.log 2>&1 || { echo "score failed" >> $LOG/protect_chain.log; exit 1; }
$PY protect_analyze.py > $LOG/protect_analyze.log 2>&1 || { echo "analysis failed" >> $LOG/protect_chain.log; exit 1; }
echo "chain finished $(date +%H:%M)" >> $LOG/protect_chain.log
