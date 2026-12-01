#!/bin/bash
# First round: render the coalitions, score them with GeoCLIP and analyse, 8 photos at a time
# (so partial results exist while the run is going).  Every stage skips what is already done.
cd "$(dirname "$0")"
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011
export PYTHONIOENCODING=utf-8
KEYS=($(python -c "import json;print(' '.join(p['key'] for p in json.load(open('${GEOBAYES_RUNS:-D:/GeoBayes_runs}/cue_scale_pilot_20261005/plan.json',encoding='utf-8'))))"))
for ((i = 0; i < ${#KEYS[@]}; i += 8)); do
  batch="${KEYS[@]:i:8}"
  $PY render_coalitions.py $batch >> $LOG/render.log 2>&1 || { echo "render failed" >> $LOG/chain.log; exit 1; }
  $PY score_coalitions.py $batch >> $LOG/score.log 2>&1 || { echo "score failed" >> $LOG/chain.log; exit 1; }
  $PY shapley_groups.py > $LOG/analyze.log 2>&1 || { echo "analysis failed" >> $LOG/chain.log; exit 1; }
  echo "batch $((i / 8 + 1)) done $(date +%H:%M)" >> $LOG/chain.log
done
echo "chain finished" >> $LOG/chain.log
