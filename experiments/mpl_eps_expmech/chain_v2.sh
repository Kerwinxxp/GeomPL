#!/usr/bin/env bash
# After the all-200 v2 extraction finishes: greedy order (pilot) -> StreetCLIP transfer -> visualisations
# -> validation scores and area curves for all images. One GPU job at a time (sharing spills VRAM).
# Log: D:/GeoBayes_runs/mpl_eps_expmech/chain_v2_log.txt
cd "$(dirname "$0")/../.."
PY="$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe"
LOG=D:/GeoBayes_runs/mpl_eps_expmech/chain_v2_log.txt
E=experiments/mpl_eps_expmech
export PYTHONIOENCODING=utf-8

# wait while a python.exe (not this shell or powershell) is running the extraction step
while powershell -NoProfile -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -like '*extract_v2.py*--step extract*' } | select -ExpandProperty ProcessId" | grep -q '[0-9]'; do
  sleep 60
done

step() {
  echo "[$(date '+%F %T')] start: $*" >> "$LOG"
  if "$@" >> "$LOG" 2>&1; then echo "[$(date '+%F %T')] ok: $*" >> "$LOG"; else echo "[$(date '+%F %T')] FAILED: $*" >> "$LOG"; fi
}

step "$PY" -u $E/extract_v2_greedy.py --step greedy --set pilot
step "$PY" $E/extract_v2_greedy.py --step transfer --set pilot
step python $E/viz_v2.py
step "$PY" $E/extract_v2.py --step score_georanker --set all
step "$PY" $E/extract_v2.py --step score_streetclip --set all
step python $E/extract_v2.py --step analyse --set all
step "$PY" $E/extract_v2_curve.py --step score_georanker --set all
step "$PY" $E/extract_v2_curve.py --step score_streetclip --set all
step python $E/extract_v2_curve.py --step analyse --set all
echo "[$(date '+%F %T')] chain finished" >> "$LOG"
