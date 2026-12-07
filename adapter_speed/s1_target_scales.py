"""Conditioning of the targets (w, beta0) = (d / h, -p0 / h), teacher-only arithmetic (no model run).

  |w|      = 1 / h                                     (how big the vector is)
  beta0    = -w . mu_slot                               (must cancel w . x to a precision far below 1 in l units)
  delta    = -w . (mu_slot - xbar_layer)                (the same offset measured from the layer-wide mean state of all slotted tokens)
  l(x)     = w . (x - xbar_layer) + delta               (identical function; xbar_layer is a per-layer constant, not per phrasing)

  venv/bin/python -W ignore adapter_speed/s1_target_scales.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402

KAPPA = math.log(99)
BANDS = {"L0-11": range(0, 12), "L12-23": range(12, 24), "L24-35": range(24, 36)}


def main():
    blob = torch.load(ct.MAPS, weights_only=False)
    calib = torch.load(ct.CALIB, weights_only=False)
    counts = blob["counts"].sum(1).astype(np.float64)
    stats = {}
    for layer in range(36):
        real = blob["maps"]["real"][layer]
        a = calib[layer]["a"]
        use = (real["strength"] > 0) & (a > 1e-3)
        mu, d, w_slot = real["center"][use].astype(np.float64), real["direction"][use].astype(np.float64), counts[use]
        h = KAPPA / a[use]
        xbar = (mu * w_slot[:, None]).sum(0) / w_slot.sum()                  # layer-wide mean of slotted tokens, from the slot centres
        w_norm = 1 / h
        beta0 = -((mu * d).sum(1)) / h
        delta = -(((mu - xbar) * d).sum(1)) / h
        stats[layer] = (np.abs(beta0), np.abs(delta), w_norm, np.linalg.norm(mu, axis=1), np.linalg.norm(mu - xbar, axis=1))
    print("percentiles 10 / 50 / 90 / 99, pooled over layers of a band")
    for band, layers in BANDS.items():
        pooled = [np.concatenate([stats[l][i] for l in layers]) for i in range(5)]
        names = ["|beta0|", "|delta| (from layer mean)", "|w| = 1/h", "|mu_slot|", "|mu_slot - xbar_layer|"]
        print(band)
        for name, v in zip(names, pooled):
            print(f"   {name:<26}" + "  ".join(f"{x:10.3g}" for x in np.percentile(v, [10, 50, 90, 99])))


if __name__ == "__main__":
    main()
