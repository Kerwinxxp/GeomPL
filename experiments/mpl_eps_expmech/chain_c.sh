#!/usr/bin/env bash
# Experiment C, GeoRanker only (user, 2026-09-25): re-order cues by GeoRanker drop per area -> select
# (drop >= 50%, area <= 30%) -> confirm with location-free SD re-render (drop >= 30%) -> C on N images.
# B (all cues) and StreetCLIP are on hold. Log: D:/GeoBayes_runs/mpl_eps_expmech/chain_c_log.txt
cd "$(dirname "$0")/../.."
PY="$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe"
LOG=D:/GeoBayes_runs/mpl_eps_expmech/chain_c_log.txt
E=experiments/mpl_eps_expmech
N=${N:-10}
export PYTHONIOENCODING=utf-8

step() {
  echo "[$(date '+%F %T')] start: $*" >> "$LOG"
  if "$@" >> "$LOG" 2>&1; then echo "[$(date '+%F %T')] ok: $*" >> "$LOG"; return 0; fi
  echo "[$(date '+%F %T')] FAILED: $*" >> "$LOG"; return 1
}

step "$PY" $E/select_c.py --mode geo --step prefix_georanker || exit 1
step python $E/select_c.py --mode geo --step select || exit 1
step "$PY" $E/select_c.py --mode geo --step confirm || exit 1
step "$PY" $E/run_v2.py --stage c1 --n $N || exit 1
step python $E/analyze_e1.py --stage c1
echo "[$(date '+%F %T')] chain finished" >> "$LOG"
