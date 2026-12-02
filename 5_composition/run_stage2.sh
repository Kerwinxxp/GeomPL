#!/usr/bin/env bash
# Detached chain, stage 2: single-cue releases of the 3-5-cue photos (render_single.py --stage 2), scores, analysis.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/cue_composition_20261021/stage2.log
echo "== start render $(date)" >> $LOG
"$PY" render_single.py --stage 2 >> $LOG 2>&1 || { echo "== ERROR render $(date)" >> $LOG; exit 1; }
for s in score_single analyze_stage2; do
  echo "== start $s $(date)" >> $LOG
  "$PY" $s.py >> $LOG 2>&1 || { echo "== ERROR $s $(date)" >> $LOG; exit 1; }
done
echo "== stage2 finished $(date)" >> $LOG
