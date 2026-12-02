"""Calibration baseline: run raw SmolLM3 (float32, greedy, zero-shot) on a stratified sample of every task and score it.

  venv/bin/python -u adapter_speed/data/build/baseline.py [--per-task 60]   -> adapter_speed/results/data_baseline_v1.json
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2]))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from score import score  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402

DATA = HERE.parent / "multitask_v1"
OUT = HERE.parents[1] / "results" / "data_baseline_v1.json"
BATCH, MAX_NEW = 6, 220


def sample(task, n, rng):
    items = [json.loads(line) for line in open(DATA / f"{task}.jsonl")]
    by_source = defaultdict(list)
    for it in items:
        by_source[it["meta"]["source"]].append(it)
    picked = []
    for source, group in by_source.items():
        picked += rng.sample(group, max(1, round(n * len(group) / len(items))))
    return picked[:n] if len(picked) > n else picked


def generate(model, tok, prompts):
    texts = [tok.apply_chat_template([{"role": "system", "content": "/no_think"}, {"role": "user", "content": p}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
    return [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out], \
           [int((o[enc["input_ids"].shape[1]:] != tok.pad_token_id).sum()) for o in out]


def summarize(rows):
    n = len(rows)
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r["score"]["correct"])
    return {"n": n, "json_ok": sum(r["score"]["json_ok"] for r in rows) / n, "schema_ok": sum(r["score"]["schema_ok"] for r in rows) / n,
            "correct": sum(r["score"]["correct"] for r in rows) / n, "median_new_tokens": sorted(r["new_tokens"] for r in rows)[n // 2],
            "correct_by_source": {s: round(sum(v) / len(v), 3) for s, v in by_source.items()}}


def rescore():
    """Score the saved replies again (after a scorer change) without generating."""
    results = json.loads(OUT.read_text())
    for task, block in results.items():
        items = {json.loads(line)["id"]: json.loads(line) for line in open(DATA / f"{task}.jsonl")}
        for row in block["rows"]:
            row["score"] = score(items[row["id"]], row["reply"])
        block["summary"] = summarize(block["rows"])
        print(task, json.dumps(block["summary"]))
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-task", type=int, default=60)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    if args.rescore:
        return rescore()
    seed_all()
    model, tok = load_model("left", FP32)
    rng = random.Random(0)
    results = {}
    for task in ("detect", "compare", "locate", "produce", "transform", "explain"):
        items = sample(task, args.per_task, rng)
        rows = []
        for start in range(0, len(items), BATCH):
            batch = items[start:start + BATCH]
            replies, lengths = generate(model, tok, [it["prompt"] for it in batch])
            rows += [{"id": it["id"], "source": it["meta"]["source"], "reply": r, "new_tokens": n, "score": score(it, r)}
                     for it, r, n in zip(batch, replies, lengths)]
        summary = summarize(rows)
        results[task] = {"summary": summary, "rows": rows}
        print(task, json.dumps(summary), flush=True)
        OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
