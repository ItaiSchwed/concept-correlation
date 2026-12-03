#!/bin/sh
# Step 7: refresh the Luna judging (30 items, deduplicated) and the tables every 20 minutes while the run chain is alive, and once more at the end.
PY=venv/bin/python
LOG=adapter_speed/results/mt_report.log
refresh() {
  LUNA_WORKERS=4 $PY -u adapter_speed/multitask_report.py --stage judge --group zeroing --n 30 >> $LOG 2>&1
  $PY adapter_speed/multitask_report.py --stage table --group zeroing > /dev/null 2>> $LOG
  if ls adapter_speed/results/multitask_runs/switch_* > /dev/null 2>&1; then
    LUNA_WORKERS=4 $PY adapter_speed/multitask_report.py --stage table --group switch > /dev/null 2>> $LOG
  fi
}
while pgrep -f "run_multitask.sh" > /dev/null; do refresh; sleep 1200; done
refresh
echo "REPORT LOOP DONE" >> $LOG
