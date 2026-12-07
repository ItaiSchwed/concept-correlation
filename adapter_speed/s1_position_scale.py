"""How much does the position scalar p_erase matter?  Teacher-only arithmetic (no model run).

For each (layer, slot): h = 4.595 / a is the distance along d from the centre to the 99% point (and to the 1% point, since b ~ 0).
If we predicted the per-layer median p_erase for every slot, the error in units of h would be |p0 - median_layer(p0)| / h.

  venv/bin/python -W ignore adapter_speed/s1_position_scale.py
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
    ratios, spread_vs_half = [], []
    for layer in range(36):
        real = blob["maps"]["real"][layer]
        a = calib[layer]["a"]
        use = (real["strength"] > 0) & (a > 1e-3)
        p0 = (real["center"] * real["direction"]).sum(-1)[use]
        h = LOGIT99 / a[use]
        ratios.append(np.abs(p0 - np.median(p0)) / h)
        spread_vs_half.append((layer, float(np.std(p0)), float(np.median(h))))
    r = np.concatenate(ratios)
    print("error of a per-layer-constant p_erase, in half-widths h (distance centre -> 99% point):")
    print("  percentiles 10/25/50/75/90:", np.percentile(r, [10, 25, 50, 75, 90]).round(2), " share of slots within 1 h: %.2f, within 0.25 h: %.2f" % ((r < 1).mean(), (r < 0.25).mean()))
    print("layer, std of p_erase across slots, median half-width h")
    for layer, sd, h in spread_vs_half[::7] + [spread_vs_half[-1]]:
        print("  L%02d  %10.3f  %8.3f" % (layer, sd, h))


if __name__ == "__main__":
    main()
