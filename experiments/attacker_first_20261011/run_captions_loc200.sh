#!/usr/bin/env bash
# Detached entry point: descriptions of every release of the loc200 run (protect_a_captions.py). Resumable.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${GEOBAYES_PY:-$HOME/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe}"
"$PY" protect_a_captions.py >> "${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011/protect_a_loc200_captions.log" 2>&1
