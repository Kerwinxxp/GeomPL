#!/bin/bash
# Top-up to 200 photos with sensitive regions (topup_fetch.py, photos.py batch 4), main line only, rules unchanged.
#   chain_topup.sh select    SAM 3 -> partition -> players -> coalitions of batch 4 -> Shapley -> cue table
#                            (then topup_stop.py fixes the stopping point)
#   chain_topup.sh protect   mechanism A (loc200) -> content cost, coarse, CLIP utility, captions -> analyses -> figures
# Every stage skips what is already done.  Progress: D:/GeoBayes_runs/attacker_first_20261011/topup.log
cd "$(dirname "$0")"
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011
L=$LOG/topup.log
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
say() { echo "$* $(date '+%m-%d %H:%M')" >> $L; }
stop() { say "ERROR $1; chain stopped"; exit 1; }
run() { local name=$1; shift; "$@" >> $LOG/${name}_topup.log 2>&1 || say "ERROR $name"; }
if [ "$1" = select ]; then
  say "select start"
  (cd ../.. && cue_extract/.venv/Scripts/python.exe experiments/attacker_first_20261011/segment.py) > $LOG/segment_topup.log 2>&1 || stop segment
  python partition.py > $LOG/partition_topup.log 2>&1 || stop partition
  python players.py >> $LOG/partition_topup.log 2>&1 || stop players
  KEYS=($(python -c "import json;print(' '.join(p['key'] for p in json.load(open('$LOG/plan.json',encoding='utf-8')) if p['batch']==4))"))
  for ((i = 0; i < ${#KEYS[@]}; i += 8)); do
    batch="${KEYS[@]:i:8}"
    run render $PY render_coalitions.py $batch
    run score $PY score_coalitions.py $batch
    say "coalitions $((i + 8 < ${#KEYS[@]} ? i + 8 : ${#KEYS[@]}))/${#KEYS[@]} done"
  done
  $PY shapley_groups.py > $LOG/analyze_topup.log 2>&1 || stop shapley_groups
  python cue_table.py > $LOG/cue_table_topup.log 2>&1 || stop cue_table
  say "select done"
elif [ "$1" = protect ]; then
  say "protect start"
  n0=$(wc -l < $LOG/protect_a_loc200.log)
  ./protect_a.sh loc200 --all
  tail -n +$((n0 + 1)) $LOG/protect_a_loc200.log | grep -q "Traceback" && say "ERROR in protect_a_loc200.log (check)"
  say "mechanism A done"
  run content $PY protect_a_content_cost.py
  run coarse $PY protect_a_coarse_utility.py
  run utility $PY protect_a_utility.py
  run captions $PY protect_a_captions.py
  say "utilities done"
  run analyze_a python protect_a_analyze.py --corpus loc200
  run analyze_a python protect_a_content_analyze.py
  run analyze_a python protect_a_coarse_analyze.py
  run analyze_a python protect_a_utility_analyze.py
  run analyze_a python protect_a_geo_utility.py
  run plots python plot_groups.py
  run plots python plot_walkthrough_a.py
  say "protect finished"
fi
