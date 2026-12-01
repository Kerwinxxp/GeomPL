#!/bin/bash
# Extension to 100 photos, step 1: SAM 3 with the frozen vocabulary on the photos not segmented yet.
cd "$(dirname "$0")/../.."
LOG=${GEOBAYES_RUNS:-D:/GeoBayes_runs}/attacker_first_20261011
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONIOENCODING=utf-8
cue_extract/.venv/Scripts/python.exe experiments/attacker_first_20261011/segment.py > $LOG/segment_ext.log 2>&1 \
  && echo "segment finished $(date +%H:%M)" >> $LOG/extend.log || echo "segment failed" >> $LOG/extend.log
