#!/usr/bin/env bash
# Detached chain: every utility measure on the two reference releases (references.py), then analyze_references.py.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/utility_tasks_20261019/references.log
for s in make sc gr; do
  echo "== start $s $(date)" >> $LOG
  "$PY" references.py $s >> $LOG 2>&1 || { echo "== ERROR $s $(date)" >> $LOG; exit 1; }
done
echo "== references finished $(date)" >> $LOG
