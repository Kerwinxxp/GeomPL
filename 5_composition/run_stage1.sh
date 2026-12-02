#!/usr/bin/env bash
# Detached chain, stage 1: single-cue releases of the two-cue photos (render_single.py), scores, analysis. Resumable.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/cue_composition_20261021/stage1.log
for s in render_single score_single analyze_stage1; do
  echo "== start $s $(date)" >> $LOG
  "$PY" $s.py >> $LOG 2>&1 || { echo "== ERROR $s $(date)" >> $LOG; exit 1; }
done
echo "== stage1 finished $(date)" >> $LOG
