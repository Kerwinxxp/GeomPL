#!/usr/bin/env bash
# E1 chain: first 10 images per category, then extend to 50 (arch 50 / comm 42 available).
# After each category: StreetCLIP scores for the same releases, then refresh the analysis.
# Every step resumes, so a failed step is simply retried (up to 3 attempts).
# Categories: all three by default. commercial failed the E0 gate for GeoRanker but passed for
# StreetCLIP (renderer works; GeoRanker ignores clothing cues) - kept, see README.
# Run: bash experiments/mpl_eps_expmech/chain_e1.sh   (log: D:/GeoBayes_runs/mpl_eps_expmech/e1_log.txt)
cd "$(dirname "$0")/../.."
PY="$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe"
LOG=D:/GeoBayes_runs/mpl_eps_expmech/e1_log.txt
export PYTHONIOENCODING=utf-8

retry() {
  for attempt in 1 2 3; do
    echo "[$(date '+%F %T')] start ($attempt): $*" >> "$LOG"
    if "$@" >> "$LOG" 2>&1; then echo "[$(date '+%F %T')] ok: $*" >> "$LOG"; return 0; fi
    echo "[$(date '+%F %T')] FAILED ($attempt): $*" >> "$LOG"
  done
  return 1
}

for N in 10 50; do
  for CAT in ${CATS:-environment architecture commercial/cultural}; do
    retry "$PY" experiments/mpl_eps_expmech/run.py --stage e1 --category "$CAT" --n "$N"
    retry "$PY" experiments/mpl_eps_expmech/score_streetclip.py --stage e1 --category "$CAT"
    retry python experiments/mpl_eps_expmech/analyze_e1.py
    retry python experiments/mpl_eps_expmech/analyze_e1.py --attacker streetclip
  done
done
echo "[$(date '+%F %T')] chain finished" >> "$LOG"
