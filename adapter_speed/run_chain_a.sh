#!/bin/bash
# Steps 3 and 2 GPU chain: flow maps, then the switch test (waits for the refit extraction to finish).
cd "$(dirname "$0")/.."
PY="venv/bin/python -W ignore -u"
$PY adapter_speed/flow_map.py --stage all > adapter_speed/results/flow_map.log 2>&1
$PY adapter_speed/flow_use.py --erasers v1 > adapter_speed/results/flow_use.log 2>&1
while [ ! -f adapter_speed/artifacts/smollm3_layer_sweep/refit/L5.pt ]; do sleep 30; done
$PY adapter_speed/switch_test.py --stage all --erasers v1 > adapter_speed/results/switch_test.log 2>&1
