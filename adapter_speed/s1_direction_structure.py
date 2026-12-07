"""How is the teacher's direction structured?  Teacher-only arithmetic on the saved maps (no model run).

Q1  intrinsic size: if every slot direction were replaced by its projection on the top-k principal directions of the layer's 2,441 directions
    (oracle coefficients), what mean cosine to the true direction remains?        -> how many numbers would a direction code need?
Q2  what determines the direction: cosine of each slot direction to the mean direction of a group of slots
        layer       all slots of the layer
        task        slots of the same task
        block       same task and same kind (item block / post block of one template)
        offset      same task, same kind, same offset from the item end, other templates (post blocks only)

  venv/bin/python -W ignore adapter_speed/s1_direction_structure.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402

KS = (1, 2, 4, 8, 16, 32, 64, 128)
BANDS = {"L0-11": range(0, 12), "L12-23": range(12, 24), "L24-35": range(24, 36)}


def slot_table(layout):
    """slot -> (task, kind, template or '-', offset)."""
    rows, base = [], 0
    for task, cap in layout["item_caps"].items():
        rows += [(task, "item", "-", j) for j in range(cap)]
    for key, cap in layout["post_caps"].items():
        task, template = key.split(":")
        rows += [(task, "post", template, j) for j in range(cap)]
    return rows


def group_cosine(d, keys, weights):
    """Weighted mean cosine to the group mean, over groups with at least 2 members (a group of one has cosine 1 with itself)."""
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    num = den = 0.0
    for idx in groups.values():
        if len(idx) < 2:
            continue
        m = d[idx].mean(0)
        cos = d[idx] @ (m / max(np.linalg.norm(m), 1e-12))
        num, den = num + float((cos * weights[idx]).sum()), den + float(weights[idx].sum())
    return num / den if den else float("nan")


def main():
    blob = torch.load(ct.MAPS, weights_only=False)
    table = slot_table(blob["layout"])
    counts = blob["counts"].sum(1).astype(np.float64)[:len(table)]            # drop the trailing null slot
    print("slots:", len(table), "| item slots:", sum(r[1] == "item" for r in table), "| post slots:", sum(r[1] == "post" for r in table))
    topk, group = defaultdict(list), defaultdict(list)
    for layer in range(36):
        real = blob["maps"]["real"][layer]
        idx = np.nonzero(real["strength"][:len(table)] > 0)[0]
        d, w = real["direction"][idx].astype(np.float64), counts[idx]
        _, _, vt = np.linalg.svd(d, full_matrices=False)
        for k in KS:
            proj = d @ vt[:k].T
            topk[layer].append(float((np.linalg.norm(proj, axis=1) * w).sum() / w.sum()))
        rows = [table[i] for i in idx]
        for kind in ("item", "post"):
            sel = np.array([r[1] == kind for r in rows])
            sub, ws, rs = d[sel], w[sel], [r for r in rows if r[1] == kind]
            sets = {"layer": [0] * len(rs), "task": [r[0] for r in rs]}
            if kind == "post":
                sets["block"] = [(r[0], r[2]) for r in rs]            # same task and template
                sets["offset"] = [(r[0], r[3]) for r in rs]           # same task and offset, other templates
            group[(kind, layer)] = [(name, group_cosine(sub, keys, ws)) for name, keys in sets.items()]
    print("\nQ1  mean cosine to the true direction when each direction is replaced by its rank-k approximation (oracle coefficients, slot-size weighted)")
    print("    k:      " + "  ".join(f"{k:>5d}" for k in KS))
    for band, layers in BANDS.items():
        print(f"    {band:<7} " + "  ".join(f"{np.mean([topk[l][i] for l in layers]):5.2f}" for i in range(len(KS))))
    for kind in ("item", "post"):
        print(f"\nQ2  {kind} slots: mean cosine of each slot's direction to the mean direction of its group (groups of one excluded, slot-size weighted)")
        names = [n for n, _ in group[(kind, 0)]]
        print("    group:  " + "  ".join(f"{n:>7}" for n in names))
        for band, layers in BANDS.items():
            print(f"    {band:<7} " + "  ".join(f"{np.nanmean([dict(group[(kind, l)])[n] for l in layers]):7.2f}" for n in names))


if __name__ == "__main__":
    main()
