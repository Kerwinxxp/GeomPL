#!/bin/bash
# Extension to 200 photos (photos.py, asked by the user 2026-10-18): the main line only, on the 100 photos of batch 3.
# SAM 3 -> partition -> players -> coalition renders and GeoCLIP scores (8 photos at a time) -> Shapley selection ->
# cue table -> mechanism A, loc200 (render + score) -> content cost, coarse utility, CLIP utility, captions ->
# analyses -> figures.  Not run: the earlier mechanism (protect_render.py) and the learned attacker.
# Rules unchanged; every stage skips what is already done.  A failed stage before the cue table stops the chain;
# later failures are logged (ERROR) and the chain goes on.  Progress: D:/GeoBayes_runs/attacker_first_20261011/extend200.log
cd "$(dirname "$0")"
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011
L=$LOG/extend200.log
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
say() { echo "$* $(date '+%m-%d %H:%M')" >> $L; }
stop() { say "ERROR $1; chain stopped"; exit 1; }
run() { local name=$1; shift; "$@" >> $LOG/${name}_ext200.log 2>&1 || say "ERROR $name"; }
say "start"
(cd ../.. && cue_extract/.venv/Scripts/python.exe experiments/attacker_first_20261011/segment.py) > $LOG/segment_ext200.log 2>&1 || stop segment
say "segment finished"
python partition.py > $LOG/partition_ext200.log 2>&1 || stop partition
python players.py >> $LOG/partition_ext200.log 2>&1 || stop players
KEYS=($(python -c "import json;print(' '.join(p['key'] for p in json.load(open('$LOG/plan.json',encoding='utf-8')) if p['batch']==3))"))
for ((i = 0; i < ${#KEYS[@]}; i += 8)); do
  batch="${KEYS[@]:i:8}"; n=$((i / 8 + 1))
  run render $PY render_coalitions.py $batch
  run score $PY score_coalitions.py $batch
  say "coalitions batch $n of $(((${#KEYS[@]} + 7) / 8)) done"
done
$PY shapley_groups.py > $LOG/analyze_ext200.log 2>&1 || stop shapley_groups
python cue_table.py > $LOG/cue_table_ext200.log 2>&1 || stop cue_table
say "cue table done"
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
say "chain finished"
