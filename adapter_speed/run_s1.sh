#!/bin/sh
# S1 (random split) runs; arguments go straight to s1_stages.py. Run only ONE model process on the GPU at a time.
#   sh adapter_speed/run_s1.sh --stage train --tag full          (every token, separate checkpoint; resumable)
#   sh adapter_speed/run_s1.sh --stage offline --split test --tag full
#   sh adapter_speed/run_s1.sh --stage behave --models m1 --tag full
cd "$(dirname "$0")/.."
exec venv/bin/python -W ignore -u adapter_speed/s1_stages.py "$@"
