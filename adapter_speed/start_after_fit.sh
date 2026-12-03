#!/bin/sh
# wait for the fit, refuse to continue unless it saved its maps, then run the Step 7 chain
while pgrep -f "multitask_erase.py --stage fit" > /dev/null; do sleep 30; done
grep -q "^saved" adapter_speed/results/mt_fit.log || { echo "FIT DID NOT SAVE; chain not started"; exit 1; }
sh adapter_speed/run_multitask.sh
