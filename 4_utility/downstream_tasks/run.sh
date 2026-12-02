#!/usr/bin/env bash
# Detached chain: the three downstream tasks on all 200 protected photos (tasks.py), then analyze_tasks.py. Resumable.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/utility_tasks_20261019/run.log
for t in scene attributes objects; do
  echo "== start $t $(date)" >> $LOG
  "$PY" tasks.py $t >> $LOG 2>&1 || { echo "== ERROR $t $(date)" >> $LOG; exit 1; }
done
echo "== tasks finished $(date)" >> $LOG
if [ -f analyze_tasks.py ]; then "$PY" analyze_tasks.py >> $LOG 2>&1 && echo "== analyze finished $(date)" >> $LOG; fi
