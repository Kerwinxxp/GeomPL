#!/usr/bin/env bash
# Detached: six extra decoy draws for the six example photos (render_extra.py), then scoring.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/cue_composition_20261021/extra.log
for s in render score; do
  echo "== start $s $(date)" >> $LOG
  "$PY" render_extra.py $s >> $LOG 2>&1 || { echo "== ERROR $s $(date)" >> $LOG; exit 1; }
done
echo "== extra finished $(date)" >> $LOG
