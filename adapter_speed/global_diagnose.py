"""Held-out slot diagnostics of the global bank: does the direction of a slot separate humor from plain on prompts NEVER used in the fit?

For every token of held-out prompts (rows disjoint in item text from the fit rows, plus the held-out produce pairs in all six templates) the coordinate
z = (x - c) . d of its slot is computed at several layers; the AUC of z against the humor label is taken per (slot, task, region) and averaged over slots.
Estimators come from the saved moments (global_erase.estimator_maps): mean, unit, and own (a direction per task: the task-specific upper bound).

  venv/bin/python -u adapter_speed/global_diagnose.py
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from global_erase import LAYOUTS, MOMENTS, SharedLayout, SharedSlotter, TASKS, capture, estimator_maps, pool_rows, region_spans  # noqa: E402
from multitask_erase import batches  # noqa: E402
from multitask_prompts import load_tokenizer  # noqa: E402
from text_utils import write_json  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402

RESULTS = HERE / "results"
DIAG_LAYERS = [35, 30, 25, 20, 15, 10, 5, 0]
ESTIMATORS = ("mean", "unit", "own")
REGIONS = ("system", "pre", "item", "post")
COLUMNS = [("detect", "item+post"), ("compare", "item+post"), ("locate", "item+post"), ("transform", "item+post"), ("explain", "item+post"),
           ("produce", "item+post"), ("produce", "pre")]


def auc_of(z, label):
    n1 = int(label.sum())
    return (rankdata(z)[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1))


def device_maps(layouts, blob, device):
    """{(layout, estimator, layer): (center, direction)} on the device; own maps are (slot, task, dim)."""
    maps = {}
    for key in LAYOUTS:
        for estimator in ESTIMATORS:
            for layer in DIAG_LAYERS:
                center, direction, _, _ = estimator_maps(layouts[key], blob["sums"][key][layer], blob["counts"][key], estimator)
                maps[(key, estimator, layer)] = (center.float().to(device), direction.float().to(device))
    return maps


def coordinate(maps, key, estimator, layer, x, slot, task):
    center, direction = maps[(key, estimator, layer)]
    if estimator == "own":
        return ((x - center[slot, task]) * direction[slot, task]).sum(-1)
    return ((x - center[slot]) * direction[slot]).sum(-1)


def collect(model, tok, rows, spans, layouts, maps):
    device = model.device
    store, handles = capture(model, DIAG_LAYERS)
    slotters = {k: SharedSlotter(layouts[k], strict=False) for k in LAYOUTS}
    acc = {k: {"slot": [], "task": [], "region": [], "label": [], "z": defaultdict(list)} for k in LAYOUTS}
    try:
        for done, (idx, enc) in enumerate(batches(rows, spans, tok, 12)):
            enc = enc.to(device)
            mask = enc["attention_mask"].bool()
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            r, c = mask.nonzero(as_tuple=True)
            position = (mask.long().cumsum(1) - 1).clamp(min=0)
            task_row = torch.tensor([TASKS.index(rows[i]["task"]) for i in idx], device=device)[r]
            label_row = torch.tensor([rows[i]["label"] for i in idx], device=device)[r]
            for key, slotter in slotters.items():
                slotter.set_batch([rows[i] for i in idx], [spans[i] for i in idx], device)
                slot = slotter(mask)[r, c]
                keep = slot != layouts[key].null
                region = ((position >= slotter.user).long() + (position >= slotter.start).long() + (position >= slotter.end).long())[r, c]
                for name, value in (("slot", slot), ("region", region), ("task", task_row), ("label", label_row)):
                    acc[key][name].append(value[keep].cpu())
                for layer in DIAG_LAYERS:
                    x = store[layer][r, c][keep].float()
                    for estimator in ESTIMATORS:
                        z = coordinate(maps, key, estimator, layer, x, slot[keep], task_row[keep])
                        acc[key]["z"][(estimator, layer)].append(z.half().cpu())
            if done % 30 == 0:
                print(f"diagnose {done * 12}/{len(rows)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return acc


def slot_aucs(acc):
    out = {}
    for key in LAYOUTS:
        slot, task, region, label = (torch.cat(acc[key][n]).numpy() for n in ("slot", "task", "region", "label"))
        group = (slot.astype(np.int64) * len(TASKS) + task) * 4 + region
        order = np.argsort(group, kind="stable")
        bounds = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1, len(order)]
        for (estimator, layer), parts in acc[key]["z"].items():
            z = torch.cat(parts).float().numpy()[order]
            cells = defaultdict(list)
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                y = label[order][lo:hi]
                if y.sum() >= 5 and (1 - y).sum() >= 5:
                    g = group[order][lo]
                    cells[f"{TASKS[(g // 4) % len(TASKS)]}:{REGIONS[g % 4]}"].append(auc_of(z[lo:hi], y))
            out[f"{key}:{estimator}:{layer}"] = {k: [float(np.mean(v)), len(v)] for k, v in cells.items()}
    return out


def table(out):
    lines = []
    for estimator in ESTIMATORS:
        lines += [f"\nestimator: {estimator}" + ("  (task-specific upper bound, not a one-for-all bank)" if estimator == "own" else ""),
                  "layout | layer | " + " | ".join(f"{t} {r}" for t, r in COLUMNS), "---|---|" + "---|" * len(COLUMNS)]
        for key in LAYOUTS:
            for layer in DIAG_LAYERS:
                cell, row = out[f"{key}:{estimator}:{layer}"], []
                for task, region in COLUMNS:
                    parts = [cell[f"{task}:{r}"] for r in (("item", "post") if region == "item+post" else (region,)) if f"{task}:{r}" in cell]
                    total = sum(n for _, n in parts)
                    row.append(f"{sum(a * n for a, n in parts) / total:.3f}" if total else "-")
                lines.append(f"{key} | L{layer} | " + " | ".join(row))
    return "\n".join(lines)


def main():
    seed_all()
    blob = torch.load(MOMENTS, weights_only=False)
    layouts = {k: SharedLayout(v["keying"], v["caps"]) for k, v in blob["layouts"].items()}
    tok = load_tokenizer()
    _, rows = pool_rows()
    spans = region_spans(tok, rows)
    model, tok = load_model("left", FP32)
    maps = device_maps(layouts, blob, model.device)
    out = slot_aucs(collect(model, tok, rows, spans, layouts, maps))
    write_json(RESULTS / "global_diagnose.json", out)
    text = table(out)
    print(text)
    (RESULTS / "global_diagnose.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
