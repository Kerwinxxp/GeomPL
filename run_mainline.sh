#!/usr/bin/env bash
# The main line in one place, one stage per block of the framework.  Every stage skips what is already on disk, so
# the same command resumes an interrupted run.
#
#   ./run_mainline.sh extract   GPU  block 1: SAM 3 masks -> partition -> players -> coalition renders + GeoCLIP
#                                    scores -> Shapley selection -> cue table           (~4 min per NEW photo)
#   ./run_mainline.sh protect   GPU  block 2: every cue gets a decoy and is redrawn; 9 eps x 4 draws, plus the
#                                    reference release R                                (~2 min per NEW photo)
#   ./run_mainline.sh mpl       GPU  block 3: GeoCLIP reads the releases and R                  (seconds per photo)
#   ./run_mainline.sh utility   GPU  block 4: content cost, coarse location, CLIP similarity, captions
#                                                                                       (~1 min per NEW photo)
#   ./run_mainline.sh tables    CPU  every result table and figure of blocks 1, 3 and 4, from the stored scores
#                                                                                       (~15 min in total)
#   ./run_mainline.sh all       extract -> protect -> mpl -> utility -> tables
#
# The photo list is RUNS/plan.json (1_extract_cues/photos.py); this script never changes it.
# Blocks 4 (downstream tasks) and 5 (composition) have their own run scripts, see their README.
# Settings (optional environment variables):
#   GEOBAYES_RUNS   where the large run data lives      default D:/GeoBayes_runs
#   GEOBAYES_PY     the Python 3.12 used for GPU work   default the uv CPython 3.12 below
# Progress: RUNS/attacker_first_20261011/mainline.log  ("ERROR" lines = a failed step; per-step logs next to it).
cd "$(dirname "$0")"
ROOT="$(pwd)"
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
SAM="$ROOT/cue_extract/.venv/Scripts/python.exe"
RUNS="${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011"
L=$RUNS/mainline.log
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[ -f "$RUNS/plan.json" ] || { echo "no $RUNS/plan.json - run  python check_setup.py  first"; exit 1; }

say()  { echo "$* $(date '+%m-%d %H:%M')" | tee -a "$L"; }
# must/try <log name> <block folder> <command...>: run the command inside the block folder; must stops on failure.
must() { local name=$1 dir=$2; shift 2; (cd "$ROOT/$dir" && "$@") >> "$RUNS/${name}_mainline.log" 2>&1 || { say "ERROR $name; stopped (see ${name}_mainline.log)"; exit 1; }; }
try()  { local name=$1 dir=$2; shift 2; (cd "$ROOT/$dir" && "$@") >> "$RUNS/${name}_mainline.log" 2>&1 || say "ERROR $name (see ${name}_mainline.log)"; }

extract_stage() {
  say "extract: start"
  must segment 1_extract_cues "$SAM" segment.py
  must partition 1_extract_cues python partition.py
  must players 1_extract_cues python players.py
  KEYS=($(python -c "import json;print(' '.join(p['key'] for p in json.load(open('$RUNS/plan.json',encoding='utf-8'))))"))
  TODO=()
  for k in "${KEYS[@]}"; do [ -f "$RUNS/scores/$k.npz" ] || TODO+=("$k"); done
  say "extract: ${#TODO[@]} of ${#KEYS[@]} photos still need coalition renders"
  for ((i = 0; i < ${#TODO[@]}; i += 8)); do
    batch="${TODO[@]:i:8}"
    try render 1_extract_cues "$PY" render_coalitions.py $batch
    try score 1_extract_cues "$PY" score_coalitions.py $batch
    say "extract: coalitions $((i + 8 < ${#TODO[@]} ? i + 8 : ${#TODO[@]}))/${#TODO[@]}"
  done
  must shapley_groups 1_extract_cues "$PY" shapley_groups.py
  must cue_table 1_extract_cues python cue_table.py
  say "extract: done"
}

protect_stage() {
  say "protect: start"
  try protect 2_protect "$PY" protect_a_render.py --corpus loc200 --all
  say "protect: done"
}

mpl_stage() {
  say "mpl: start"
  try mpl 3_mpl "$PY" protect_a_score.py --corpus loc200
  say "mpl: done"
}

utility_stage() {
  say "utility: start"
  try content 4_utility "$PY" protect_a_content_cost.py
  try coarse 4_utility "$PY" protect_a_coarse_utility.py
  try utility 4_utility "$PY" protect_a_utility.py
  try captions 4_utility "$PY" protect_a_captions.py
  say "utility: done"
}

tables_stage() {
  say "tables: start"
  try tables 1_extract_cues python plot_groups.py
  try tables 3_mpl python protect_a_analyze.py --corpus loc200
  try tables 3_mpl python plot_walkthrough_a.py
  try tables 4_utility python protect_a_content_analyze.py
  try tables 4_utility python protect_a_coarse_analyze.py
  try tables 4_utility python protect_a_utility_analyze.py
  try tables 4_utility python protect_a_geo_utility.py
  say "tables: done"
}

case "$1" in
  extract) extract_stage ;;
  protect) protect_stage ;;
  mpl)     mpl_stage ;;
  utility) utility_stage ;;
  tables)  tables_stage ;;
  all)     extract_stage; protect_stage; mpl_stage; utility_stage; tables_stage ;;
  *)       sed -n '2,21p' "$0" ;;
esac
