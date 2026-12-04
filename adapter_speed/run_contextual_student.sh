#!/bin/sh
# Resumable phase-A student training. Checkpoint every ten batches; run only one model process on the GPU.
cd "$(dirname "$0")/.."
exec venv/bin/python -W ignore -u adapter_speed/contextual_student.py --stage train --variant "${1:-state}"
