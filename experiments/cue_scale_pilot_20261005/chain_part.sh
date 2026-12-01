#!/bin/bash
# Item 5 after items 3: wait for the rest-removal renders + rescoring, then render and score the
# partition coalitions, then run analyze_v2 (item 3) and analyze_partition (item 5).
cd "$(dirname "$0")"
PY=~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe
LOG=D:/GeoBayes_runs/cue_scale_pilot_20261005
until [ -f $LOG/score_rest.log ] && [ $(grep -c "geoclip pilot" $LOG/score_rest.log) -ge 48 ]; do
  grep -q Traceback $LOG/render_rest.log $LOG/score_rest.log 2>/dev/null && { echo "rest failed"; exit 1; }; sleep 30; done
$PY analyze_v2.py > $LOG/analyze_v2.log 2>&1 || { echo "analyze_v2 failed"; exit 1; }
echo "item 3 done"
$PY render_partition.py > $LOG/render_part.log 2>&1 || { echo "render_part failed"; exit 1; }
$PY score.py --model geoclip --set part > $LOG/score_part.log 2>&1 || { echo "score_part failed"; exit 1; }
$PY analyze_partition.py > $LOG/analyze_part.log 2>&1 || { echo "analyze_partition failed"; exit 1; }
echo "chain finished"
