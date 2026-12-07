"""How many free numbers are in (p_erase, p_1%, p_99%)?  Uses the teacher's per-(layer, slot) logistic calibration  logit P(funny) = a z + b,  z = (x - c) . d.

  1% / 99% targets:  t = (logit(p) - b) / a   ->  t99 - t01 = 2 * 4.595 / a,   (t01 + t99) / 2 = -b / a
  erase target:      z = 0  (the centre c = count-weighted mean of the two class means), where P = sigmoid(b)

  venv/bin/python -W ignore adapter_speed/s1_scalar_structure.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402

LOGIT99 = math.log(0.99 / 0.01)


def main():
    blob = torch.load(ct.MAPS, weights_only=False)
    calib = torch.load(ct.CALIB, weights_only=False)
    counts = blob["counts"]
    balance = counts.min(1) / np.maximum(counts.sum(1), 1)
    allb, alla, allw = [], [], []
    per_layer = []
    for layer in range(36):
        real = blob["maps"]["real"][layer]
        a, b = calib[layer]["a"], calib[layer]["b"]
        use = (real["strength"] > 0) & (a > 1e-3)
        p_centre = 1 / (1 + np.exp(-b[use]))
        per_layer.append((layer, int(use.sum()), float(np.median(np.abs(b[use]))), float(np.median(p_centre)), float(np.median(a[use])),
                          float(np.std(np.log(a[use])))))
        allb.append(b[use]); alla.append(a[use]); allw.append(counts.sum(1)[use])
    b, a, w = map(np.concatenate, (allb, alla, allw))
    half_width = LOGIT99 / a                                # 1% and 99% sit at -h and +h around the point where P = 50% ...
    shift = -b / a                                          # ... which itself sits at z = shift (0 is the centre)
    print("slots x layers:", len(b))
    print("P(funny) at the centre z = 0 (= sigmoid(b)): percentiles 5/25/50/75/95:", np.percentile(1 / (1 + np.exp(-b)), [5, 25, 50, 75, 95]).round(3))
    print("|b| (logit units) percentiles 5/25/50/75/95:", np.percentile(np.abs(b), [5, 25, 50, 75, 95]).round(3), " (4.595 = the 1%/99% logit)")
    print("asymmetry |shift| / half_width = |b| / 4.595: median %.3f, 90th pct %.3f" % (np.median(np.abs(b)) / LOGIT99, np.percentile(np.abs(b), 90) / LOGIT99))
    print("slope a: median %.3f, 5-95 pct %s" % (np.median(a), np.percentile(a, [5, 95]).round(3)))
    print("class balance (smaller class share) percentiles 5/50/95:", np.percentile(balance[balance > 0], [5, 50, 95]).round(3))
    print("per layer: spread of log a across slots (std): min %.2f median %.2f max %.2f;  spread of median log a across layers: %.2f"
          % (min(x[5] for x in per_layer), np.median([x[5] for x in per_layer]), max(x[5] for x in per_layer), np.std([math.log(x[4]) for x in per_layer])))
    print("layer, slots, median|b|, median P at centre, median a, std log a")
    for row in per_layer[::5] + [per_layer[-1]]:
        print("  L%02d  %5d  %.3f  %.3f  %.3f  %.3f" % row)


if __name__ == "__main__":
    main()
