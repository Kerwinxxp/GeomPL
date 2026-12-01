#!/usr/bin/env bash
# Mechanism A: render, then score.  protect_a.sh [corpus variant: all | loc200] [--all]
# Without --all the 10 pilot photos; with --all every photo of the cue table.  Rerunning resumes an interrupted run.
# Log: D:/GeoBayes_runs/attacker_first_20261011/protect_a[_<variant>].log
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
V="${1:-all}"
if [ "$V" = all ]; then LOG="${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011/protect_a.log"; else LOG="${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011/protect_a_$V.log"; fi
{
  echo "== render $(date)"; "$PY" protect_a_render.py --corpus "$V" "${@:2}"
  echo "== score $(date)";  "$PY" protect_a_score.py --corpus "$V"
  echo "== done $(date)"
} >> "$LOG" 2>&1
