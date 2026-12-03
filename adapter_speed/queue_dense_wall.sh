#!/bin/sh
# Queue the dense-wall smoke check and full run after the current multitask chain exits.
# The chain's switch process is PID 91676, owned by run_multitask.sh (PID 12132).
set -eu
cd "$(dirname "$0")/.."
LOG=adapter_speed/results/dense_wall_queue.log
printf '%s waiting for current multitask chain (PID 12132)\n' "$(date -Iseconds)" >> "$LOG"
while kill -0 12132 2>/dev/null; do
  sleep 15
done
printf '%s current multitask chain finished; starting smoke check\n' "$(date -Iseconds)" >> "$LOG"
venv/bin/python -u adapter_speed/dense_wall.py --stage smoke >> "$LOG" 2>&1
printf '%s smoke check passed; starting dense-wall experiment\n' "$(date -Iseconds)" >> "$LOG"
venv/bin/python -u adapter_speed/dense_wall.py --stage run >> "$LOG" 2>&1
printf '%s dense-wall experiment finished\n' "$(date -Iseconds)" >> "$LOG"
