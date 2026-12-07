"""Training status in one table: START values next to NOW (and the latest log line), plus progress and time left.

  venv/bin/python adapter_speed/s1_train_status.py [log]            (default: results/s1_readout_train.log)
START = mean of the first 5 logged lines (batches 10 to 50), NOW = mean of the last 10 logged lines (batch-level numbers are noisy).
"""
import os
import re
import sys
import time
from pathlib import Path

LOG = Path(__file__).resolve().parent / "results" / "s1_readout_train.log"
LINE = re.compile(r"batch=(\d+)/(\d+) loss=([\d.]+) erase_miss=([\d.]+) cos_gap=([\d.]+) reading=([\d.]+)")
FIELDS = (("cosine gap (0 = same direction)", 4), ("reading loss", 5), ("erase miss (0 = same edit)", 3), ("total loss", 2))


def main(path):
    rows = [tuple(float(v) for v in m.groups()) for m in map(LINE.match, open(path)) if m]
    done, total = int(rows[-1][0]), int(rows[-1][1])
    mean = lambda sel, i: sum(r[i] for r in sel) / len(sel)
    first, last = rows[:5], rows[-10:]
    print(f"batch {done}/{total} ({100 * done / total:.1f}%)")
    print(f"{'':34}{'START':>9}{'NOW':>9}{'latest':>9}")
    for name, i in FIELDS:
        print(f"{name:<34}{mean(first, i):>9.3f}{mean(last, i):>9.3f}{rows[-1][i]:>9.3f}")
    elapsed = time.time() - os.stat(path).st_birthtime
    print(f"elapsed {elapsed / 60:.0f} min, about {(total - done) * elapsed / done / 60:.0f} min left")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else LOG)
