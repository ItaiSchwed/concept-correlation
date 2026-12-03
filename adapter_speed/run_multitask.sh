#!/bin/sh
# Step 7 driver: eval set, smoke test (aborts the chain if the hooks are wrong), zeroing runs, calibration, switching runs. Resumable.
set -e
PY=venv/bin/python
$PY -u adapter_speed/multitask_erase.py --stage evalset
$PY -u adapter_speed/multitask_erase.py --stage smoke
$PY -u adapter_speed/multitask_erase.py --stage run --group zeroing
$PY -u adapter_speed/multitask_erase.py --stage calibrate
$PY -u adapter_speed/multitask_erase.py --stage run --group switch
