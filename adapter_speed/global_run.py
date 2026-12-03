"""Evaluation of the global bank (global_erase.py): held-out slot diagnostics, zeroing and on/off switching runs, tables.

  venv/bin/python -u adapter_speed/global_run.py --stage run --group zero    # or switch
  venv/bin/python -u adapter_speed/global_run.py --stage table --group zero  # scripted metrics + Luna humor level of produce / transform outputs

Condition names: raw | <mode>.<layout>.<wall>.<kind> with mode zero|funny|plain (coordinate set to 0 = the task-averaged class midpoint, or to the class-mean level
of humorous / plain prompts), layout structured|user_end, wall dense (all 36 blocks) | sparse (every 5th block 5-35) | L<k>, kind real|control (random directions, same sizes).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from global_erase import N_LAYERS, SharedLayout, SharedSlotter, bank_path, region_spans  # noqa: E402
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from multitask_erase import EVAL_IDS, RegionAdapter, batches, generate_rows  # noqa: E402
from multitask_prompts import benchmark_rows, fields_from_inputs, load_tokenizer  # noqa: E402
from produce_pairs import ARMS, BENCH, render_arm  # noqa: E402
from score import extract_json, score, text_of  # noqa: E402
from text_utils import read_json, write_json  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402

RESULTS = HERE / "results"
EVAL_N = {"detect": 120, "compare": 100, "locate": 40, "transform": 40, "explain": 40}   # prefixes of the shuffled eval ids
HUMOR_CACHE = RESULTS / "humor_cache.json"
SPARSE = [35, 30, 25, 20, 15, 10, 5]


def runs_dir(estimator):
    return RESULTS / f"global_runs_{estimator}"


def load_bank(estimator):
    blob = torch.load(bank_path(estimator), weights_only=False)
    return {k: SharedLayout(v["keying"], v["caps"]) for k, v in blob["layouts"].items()}, blob["banks"]


def fits_caps(layout, span):
    n, user, start, end = span
    caps = layout.caps
    if layout.keying == "user_end":
        return n - user <= caps["user"]
    return start - user <= caps["pre"] and end - start <= caps["item"] and n - end <= caps["post"]


def produce_eval_rows():
    rows = []
    for line in open(BENCH / "produce_pairs.jsonl"):
        r = json.loads(line)
        if r["meta"]["split"] == "eval":
            _, r["fields"] = render_arm(r["meta"]["condition"], r["template_id"], r["inputs"]["setup"], r["inputs"]["mechanism"], r["meta"]["max_words"])
            rows.append(r)
    return rows


def eval_rows(tok, layouts):
    """Benchmark eval items (prefixes of the fixed shuffled ids) plus the held-out produce pairs, minus prompts longer than any fitted slot block."""
    ids, bench = read_json(EVAL_IDS), {r["id"]: r for r in benchmark_rows()}
    rows = [bench[i] for task in EVAL_N for i in ids[task][:EVAL_N[task]]] + produce_eval_rows()
    spans = region_spans(tok, rows)
    keep = [i for i, s in enumerate(spans) if all(fits_caps(layout, s) for layout in layouts.values())]
    return [rows[i] for i in keep], [spans[i] for i in keep], len(rows) - len(keep)


# ------------------------------------------------------------------ conditions
def parse(name):
    mode, layout, wall, kind = name.split(".")
    layers = {"dense": list(range(N_LAYERS)), "sparse": SPARSE}.get(wall) or [int(wall[1:])]
    return mode, layout, layers, kind


def condition_list(group):
    zero = [f"zero.structured.{w}.{k}" for w in ("dense", "sparse") for k in ("real", "control")] + ["zero.structured.L35.real", "zero.structured.L20.real",
           "zero.user_end.dense.real", "zero.user_end.dense.control"]
    switch = [f"{m}.structured.{w}.{k}" for w in ("dense", "sparse", "L15", "L10") for k in ("real", "control") for m in ("funny", "plain")]  # L15/L10: the old per-template bank switched there
    return ["raw"] + {"zero": zero, "switch": switch}[group]


def make_adapter(banks, layouts, name, model):
    mode, layout, layers, kind = parse(name)
    entries = {}
    for layer in layers:
        entry = dict(banks[layout][layer][kind])
        if mode != "zero":
            entry["target"] = (1 if mode == "funny" else -1) * entry["level"]
        entries[layer] = entry
    return RegionAdapter(entries, layers, SharedSlotter(layouts[layout])).install(model, only_prefill=True)


def stage_run(group, estimator):
    seed_all()
    layouts, banks = load_bank(estimator)
    model, tok = load_model("left", FP32)
    rows, spans, dropped = eval_rows(tok, layouts)
    print(f"{len(rows)} eval prompts ({dropped} dropped: longer than a fitted slot block)", flush=True)
    runs_dir(estimator).mkdir(parents=True, exist_ok=True)
    for name in condition_list(group):
        path = runs_dir(estimator) / f"{name}.json"
        if path.exists():
            continue
        adapter = None if name == "raw" else make_adapter(banks, layouts, name, model)
        replies = generate_rows(model, tok, rows, spans, adapter)
        if adapter is not None:
            adapter.remove()
        by_task = defaultdict(list)
        for r in rows:
            by_task[r["task"]].append({**replies[r["id"]], "score": score(r, replies[r["id"]]["reply"]), "meta": {k: r["meta"].get(k) for k in ("condition", "direction", "mechanism", "source")}})
        write_json(path, by_task)
        det = by_task["detect"]
        print(name, "detect acc", round(sum(x["score"]["correct"] for x in det) / len(det), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("run",), required=True)
    parser.add_argument("--group", default="zero")
    parser.add_argument("--estimator", default="unit")
    args = parser.parse_args()
    stage_run(args.group, args.estimator)
