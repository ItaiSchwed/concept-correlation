#!/bin/sh
# Step 9 stage T chain: dense per-template teacher fit -> calibrate -> zeroing/switching runs. Restartable (each stage skips finished work).
cd "$(dirname "$0")/.."
PY="venv/bin/python -W ignore -u adapter_speed/contextual_teacher.py"
[ -f adapter_speed/artifacts/contextual_teacher_maps.pt ] || $PY --stage fit
[ -f adapter_speed/artifacts/contextual_teacher_calib.pt ] || $PY --stage calibrate
$PY --stage run
