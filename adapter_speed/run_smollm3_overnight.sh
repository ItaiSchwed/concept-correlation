#!/bin/sh
# Full validation-selected SmolLM3 AE experiment. Run from repo root.
set -eu
PYTHON="venv/bin/python"
LOG="adapter_speed/results/smollm3_overnight.log"
mkdir -p adapter_speed/results
printf '\n=== Optuna validation search: 40 trials ===\n' >> "$LOG"
"$PYTHON" -u adapter_speed/search_smollm3_ae.py --stage search --trials 40 --epochs 100 >> "$LOG" 2>&1
printf '\n=== Repeat top 3 configs across 3 seeds ===\n' >> "$LOG"
"$PYTHON" -u adapter_speed/search_smollm3_ae.py --stage repeats --top 3 --seeds 3 --epochs 100 >> "$LOG" 2>&1
printf '\n=== Finalize selected config and test once ===\n' >> "$LOG"
"$PYTHON" -u adapter_speed/search_smollm3_ae.py --stage finalize --epochs 100 >> "$LOG" 2>&1
printf '\n=== Final layer-level plots ===\n' >> "$LOG"
"$PYTHON" -u adapter_speed/train_smollm3.py --stage layer-eval >> "$LOG" 2>&1
printf '\n=== Final full-model eval ===\n' >> "$LOG"
"$PYTHON" -u adapter_speed/train_smollm3.py --stage model-eval --batch-size 2 --max-new-tokens 12 >> "$LOG" 2>&1
printf '\n=== COMPLETE ===\n' >> "$LOG"
