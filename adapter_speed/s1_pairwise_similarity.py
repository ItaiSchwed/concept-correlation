"""Pairwise similarity of teacher directions, without the group-size inflation of "cosine to the group mean".

For post slots (template wording after the item), mean cosine between the directions of two slots that are
  same_offset      same task, same offset after the item end, different template        (up to 6 templates)
  adjacent         same task and template, offsets differing by 1
  far              same task and template, offsets differing by 10 or more
  other_task       different task, same offset
and, for reference, the split-half reproducibility of ONE slot (teacher A vs teacher B, same slot).
If the template did not matter, `same_offset` would equal the cosine between two independent estimates of the same direction.

  venv/bin/python -W ignore adapter_speed/s1_pairwise_similarity.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402
from s1_direction_structure import BANDS, slot_table  # noqa: E402
from s1_noise_ceiling import HALF  # noqa: E402


def mean_cos(pairs, d, w):
    if not pairs:
        return float("nan")
    i, j = np.array(pairs).T
    weight = np.sqrt(w[i] * w[j])
    return float(((d[i] * d[j]).sum(1) * weight).sum() / weight.sum())


def main():
    blob = torch.load(ct.MAPS, weights_only=False)
    halves = {n: torch.load(HALF(n), weights_only=False) for n in "AB"}
    table = slot_table(blob["layout"])
    counts = blob["counts"].sum(1).astype(np.float64)[:len(table)]
    post = [i for i, r in enumerate(table) if r[1] == "post"]
    by_key = {(table[i][0], table[i][2], table[i][3]): i for i in post}          # (task, template, offset) -> slot
    kinds = defaultdict(list)
    for (task, template, offset), i in by_key.items():
        for other_template in {k[1] for k in by_key if k[0] == task}:
            j = by_key.get((task, other_template, offset))
            if j is not None and other_template > template:
                kinds["same_offset"].append((i, j))
        for delta, name in ((1, "adjacent"), (10, "far")):
            j = by_key.get((task, template, offset + delta))
            if j is not None:
                kinds[name].append((i, j))
        for other_task in {k[0] for k in by_key if k[0] != task}:
            for other_template in {k[1] for k in by_key if k[0] == other_task}:
                j = by_key.get((other_task, other_template, offset))
                if j is not None and other_task > task:
                    kinds["other_task"].append((i, j))
    rows = defaultdict(lambda: defaultdict(list))
    for layer in range(36):
        real = blob["maps"]["real"][layer]
        ok = real["strength"][:len(table)] > 0
        d = real["direction"][:len(table)].astype(np.float64)
        for name, pairs in kinds.items():
            keep = [(i, j) for i, j in pairs if ok[i] and ok[j]]
            rows[name][layer] = mean_cos(keep, d, counts)
        a, b = halves["A"]["maps"][layer], halves["B"]["maps"][layer]
        use = np.array([(a["strength"][i] > 0) and (b["strength"][i] > 0) for i in post])
        da, db = a["direction"].numpy()[post][use], b["direction"].numpy()[post][use]
        w = counts[post][use]
        rows["split_half_same_slot"][layer] = float(((da * db).sum(1) * w).sum() / w.sum())
    print("pairs:", {k: len(v) for k, v in kinds.items()})
    print("mean cosine between two post-slot directions, by layer band")
    print("    " + "".join(f"{b:>10}" for b in BANDS))
    for name, per_layer in rows.items():
        print(f"{name:<22}" + "".join(f"{np.nanmean([per_layer[l] for l in layers]):10.2f}" for layers in BANDS.values()))


if __name__ == "__main__":
    main()
