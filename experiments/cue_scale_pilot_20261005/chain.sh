#!/bin/bash
# After rendering: score both attackers on calibration + pilot sets, then analyse.
cd "$(dirname "$0")"
PY=~/AppData/Roaming/uv/python/cpython-3.12.13-windows-x86_64-none/python.exe
LOG=D:/GeoBayes_runs/cue_scale_pilot_20261005
until [ $(grep -c rendered $LOG/render.log) -ge 20 ]; do grep -q Traceback $LOG/render.log && exit 1; sleep 20; done
$PY score.py --model geoclip --set pilot > $LOG/score_geoclip.log 2>&1 || exit 1
$PY score.py --model georanker --set calib > $LOG/score_gr_calib.log 2>&1 || exit 1
$PY score.py --model georanker --set pilot > $LOG/score_gr_pilot.log 2>&1 || exit 1
$PY analyze.py > $LOG/analyze.log 2>&1
echo chain finished
