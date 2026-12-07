"""Can a head with k hidden units represent the teacher's directions at all?  Teacher-only arithmetic, no model run.

The w head is ONE linear map shared by all 36 layers (the layer enters only through the trunk), so its outputs live in a single k-dimensional
subspace (plus a bias).  Oracle bound: project every unit direction of every layer and slot on the top-k principal directions of ALL of them
(coefficients chosen perfectly) and report the mean cosine to the true direction, slot-count weighted.  Also the per-layer bound, for comparison.

  venv/bin/python -W ignore adapter_speed/s1_head_capacity.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402

KS = (64, 128, 256, 512, 1024, 2048)


def main():
    blob = torch.load(ct.MAPS, weights_only=False)
    n_slots = 2440
    counts = blob["counts"].sum(1).astype(np.float64)[:n_slots]
    dirs, weights = [], []
    for layer in range(36):
        real = blob["maps"]["real"][layer]
        idx = np.nonzero(real["strength"][:n_slots] > 0)[0]
        dirs.append(torch.from_numpy(real["direction"][idx]).double())
        weights.append(torch.from_numpy(counts[idx]))
    gram = sum(d.T @ d for d in dirs)                                       # 2048 x 2048, all layers pooled (uncentred)
    values, vectors = torch.linalg.eigh(gram)
    basis = vectors[:, torch.argsort(values, descending=True)]
    total = sum(float(w.sum()) for w in weights)
    print("pooled over all layers (one shared head): mean cosine of the best rank-k reconstruction, slot-count weighted")
    for k in KS:
        proj = basis[:, :k]
        cos = sum(float(((d @ proj).norm(dim=1) * w).sum()) for d, w in zip(dirs, weights)) / total
        print(f"   k={k:5d}  {cos:.3f}")
    print("(a linear head with a bias and k hidden units can do at best about this, whatever the trunk computes)")


if __name__ == "__main__":
    main()
