#!/bin/sh
# Chain (one GPU process at a time, stops at the first failure):
#   1. behavioural erase with half-teachers A / B (+ raw reference)
#   2. retrain m0/m1/m2 on EVERY token (separate checkpoint, tag "full")
#   3. offline checks of the retrained models on test and on a train sample
cd "$(dirname "$0")/.."
venv/bin/python -W ignore -u adapter_speed/s1_half_teacher_behavior.py --stage run &&
venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage train --tag full &&
venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage offline --split test --tag full &&
venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage offline --split train --tag full
