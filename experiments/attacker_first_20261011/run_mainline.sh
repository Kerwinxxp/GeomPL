#!/usr/bin/env bash
# The main line in one place.  Every stage skips what is already on disk, so the same command resumes an interrupted
# run, and on a finished run it only recomputes the cheap tables and figures.
#
#   ./run_mainline.sh select     GPU   SAM 3 masks -> partition -> players -> coalition renders + GeoCLIP scores
#                                      -> Shapley selection -> cue table            (~4 min per NEW photo)
#   ./run_mainline.sh protect    GPU   mechanism A (loc200): releases at 9 eps x 4 draws, then GeoCLIP scores
#                                                                                   (~2 min per NEW photo)
#   ./run_mainline.sh utility    GPU   content cost, coarse location utility, CLIP similarity, captions
#   ./run_mainline.sh analyze    CPU   ANALYSIS_*.md and *_stats.json from the stored scores      (minutes)
#   ./run_mainline.sh figures    CPU   fig_groups*.png, fig_a_walk_*.png                          (minutes)
#   ./run_mainline.sh all        select -> protect -> utility -> analyze -> figures
#
# The photo list is RUNS/plan.json (photos.py); this script never changes it.
# Settings (optional environment variables):
#   GEOBAYES_RUNS   where the large run data lives      default D:/GeoBayes_runs
#   GEOBAYES_PY     the Python 3.12 used for GPU work   default the uv CPython 3.12 below
# Progress: RUNS/attacker_first_20261011/mainline.log  ("ERROR" lines = a failed stage; per-stage logs next to it).
# This file replaces the dated chain_*.sh scripts, which are kept only as the record of how each batch was run.
cd "$(dirname "$0")"
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
RUNS="${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011"
L=$RUNS/mainline.log
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[ -f "$RUNS/plan.json" ] || { echo "no $RUNS/plan.json - run scripts/check_setup.py first"; exit 1; }

say()  { echo "$* $(date '+%m-%d %H:%M')" | tee -a "$L"; }
must() { local name=$1; shift; "$@" >> "$RUNS/${name}_mainline.log" 2>&1 || { say "ERROR $name; stopped (see ${name}_mainline.log)"; exit 1; }; }
try()  { local name=$1; shift; "$@" >> "$RUNS/${name}_mainline.log" 2>&1 || say "ERROR $name (see ${name}_mainline.log)"; }

select_stage() {
  say "select: start"
  must segment bash -c "cd ../.. && cue_extract/.venv/Scripts/python.exe experiments/attacker_first_20261011/segment.py"
  must partition python partition.py
  must players python players.py
  KEYS=($(python -c "import json;print(' '.join(p['key'] for p in json.load(open('$RUNS/plan.json',encoding='utf-8'))))"))
  TODO=()
  for k in "${KEYS[@]}"; do [ -f "$RUNS/scores/$k.npz" ] || TODO+=("$k"); done
  say "select: ${#TODO[@]} of ${#KEYS[@]} photos still need coalition renders"
  for ((i = 0; i < ${#TODO[@]}; i += 8)); do
    batch="${TODO[@]:i:8}"
    try render "$PY" render_coalitions.py $batch
    try score "$PY" score_coalitions.py $batch
    say "select: coalitions $((i + 8 < ${#TODO[@]} ? i + 8 : ${#TODO[@]}))/${#TODO[@]}"
  done
  must shapley_groups "$PY" shapley_groups.py
  must cue_table python cue_table.py
  say "select: done"
}

protect_stage() {
  say "protect: start"
  n0=$(wc -l < "$RUNS/protect_a_loc200.log" 2>/dev/null || echo 0)
  ./protect_a.sh loc200 --all
  tail -n +$((n0 + 1)) "$RUNS/protect_a_loc200.log" | grep -q "Traceback" && say "ERROR in protect_a_loc200.log (check)"
  say "protect: done"
}

utility_stage() {
  say "utility: start"
  try content "$PY" protect_a_content_cost.py
  try coarse "$PY" protect_a_coarse_utility.py
  try utility "$PY" protect_a_utility.py
  try captions "$PY" protect_a_captions.py
  say "utility: done"
}

analyze_stage() {
  say "analyze: start"
  try analyze python protect_a_analyze.py --corpus loc200
  try analyze python protect_a_content_analyze.py
  try analyze python protect_a_coarse_analyze.py
  try analyze python protect_a_utility_analyze.py
  try analyze python protect_a_geo_utility.py
  say "analyze: done"
}

figures_stage() {
  say "figures: start"
  try figures python plot_groups.py
  try figures python plot_walkthrough_a.py
  say "figures: done"
}

case "$1" in
  select)  select_stage ;;
  protect) protect_stage ;;
  utility) utility_stage ;;
  analyze) analyze_stage ;;
  figures) figures_stage ;;
  all)     select_stage; protect_stage; utility_stage; analyze_stage; figures_stage ;;
  *)       sed -n '2,19p' "$0" ;;
esac
