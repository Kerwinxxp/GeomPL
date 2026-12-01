#!/bin/bash
# Extension to 100 photos (photos.py), after seg_extend.sh: partition and players for the new photos, then,
# 8 new photos at a time, the whole pipeline (coalition renders -> GeoCLIP scores -> Shapley selection -> cue
# table -> protection renders -> scores), so that finished photos accumulate while the run is going.
# Every stage skips what is already done.  A failed stage is logged (ERROR) and the chain goes on.
cd "$(dirname "$0")"
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011
export PYTHONIOENCODING=utf-8
until grep -q "segment finished\|segment failed" $LOG/extend.log 2>/dev/null; do sleep 30; done
if grep -q "segment failed" $LOG/extend.log; then echo "ERROR segmentation; chain stopped" >> $LOG/extend.log; exit 1; fi
python partition.py > $LOG/partition_ext.log 2>&1 || { echo "ERROR partition; chain stopped" >> $LOG/extend.log; exit 1; }
python players.py >> $LOG/partition_ext.log 2>&1 || { echo "ERROR players; chain stopped" >> $LOG/extend.log; exit 1; }
KEYS=($(python -c "import json;print(' '.join(p['key'] for p in json.load(open('$LOG/plan.json',encoding='utf-8')) if p['batch']==2))"))
step() { "${@:2}" >> $LOG/$1_ext.log 2>&1 || echo "ERROR $1 batch $n $(date +%H:%M)" >> $LOG/extend.log; }
analyse() {
  $PY protect_analyze.py > $LOG/protect_analyze.log 2>&1
  python protect_model_read.py > $LOG/protect_model.log 2>&1
  python learned_attacker.py > $LOG/learned.log 2>&1
  python learned_attacker.py anchors > $LOG/learned_anchors.log 2>&1
}
for ((i = 0; i < ${#KEYS[@]}; i += 8)); do
  batch="${KEYS[@]:i:8}"; n=$((i / 8 + 1))
  step render $PY render_coalitions.py $batch
  step score $PY score_coalitions.py $batch
  $PY shapley_groups.py > $LOG/analyze.log 2>&1 || echo "ERROR shapley batch $n" >> $LOG/extend.log
  python cue_table.py > $LOG/cue_table.log 2>&1 || echo "ERROR cue_table batch $n" >> $LOG/extend.log
  step protect_render $PY protect_render.py $batch
  step protect_score $PY protect_score.py $batch
  echo "batch $n done $(date +%H:%M)" >> $LOG/extend.log
  analyse &
done
wait
analyse
python plot_groups.py > $LOG/plot.log 2>&1; python plot_protect.py >> $LOG/plot.log 2>&1
echo "chain finished $(date +%H:%M)" >> $LOG/extend.log
