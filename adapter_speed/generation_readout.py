"""Greedy first-answer-token readout for the v3 chat-formatted generation prompts.

Measures whether the next generated token supports a humorous vs non-humorous framing.
This is a fast task-compliance proxy, not a substitute for judging generated text quality.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from generation_pilot_v3 import (LAYER, PROMPTS, format_task_prompt, select_inputs)  # noqa: E402
from switch_test import adapter_for, build_rank_one  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402
from wall_eraser import LAYERS, MAP_PATH, PositionWall  # noqa: E402

OUT = HERE / "results" / "generation_readout_v1.json"
CONDITIONS = ("raw", "wall_off", "set_funny_L20")


def candidate_ids(tok):
    """Compare likely initial tokens for a humorous vs neutral continuation.

    These candidates are only a lexical readout proxy. A follow-up should validate it against actual
    first-token generation on a held-out prompt subset before using it at scale.
    """
    options = {
        "humor": [" Ha", " Sure", " Well", " Apparently", " Somehow"],
        "neutral": [" The", " It", " This", " Authorities", " According"],
    }
    ids = {}
    for label, words in options.items():
        ids[label] = sorted({tok.encode(word, add_special_tokens=False)[0] for word in words})
    return ids


def compute_logits(model, tok, prompts, adapter=None, layer=None):
    if adapter is not None:
        adapter.install(model, only_prefill=True, layer=layer)
    scores = []
    try:
        for start in range(0, len(prompts), 8):
            enc = tok(prompts[start:start + 8], return_tensors="pt", padding=True,
                      truncation=True, max_length=512).to(model.device)
            if adapter is not None:
                adapter.prepare(enc["attention_mask"])
            with torch.inference_mode():
                logits = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            scores.append(logits.cpu().numpy())
    finally:
        if adapter is not None:
            adapter.remove()
    return np.concatenate(scores)


def summarize(values, labels, ids):
    funny_ids, neutral_ids = ids["humor"], ids["neutral"]
    funny = np.logaddexp.reduce(values[:, funny_ids], axis=1) - np.log(len(funny_ids))
    neutral = np.logaddexp.reduce(values[:, neutral_ids], axis=1) - np.log(len(neutral_ids))
    score = funny - neutral
    pred = (score > 0).astype(int)
    y = np.asarray(labels, dtype=int)
    mcc = float(np.mean((pred == y)))
    return {"accuracy_proxy": mcc, "mean_score_funny_sources": float(score[y == 1].mean()),
            "mean_score_plain_sources": float(score[y == 0].mean()),
            "p_humor_token_given_funny_source": float(pred[y == 1].mean()),
            "p_humor_token_given_plain_source": float(pred[y == 0].mean())}


def main():
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    model, tok = load_model("left", FP32)
    inputs = select_inputs()
    options = candidate_ids(tok)
    records = inputs["Continue"]
    labels = [row["source_label"] for row in records]
    prompts = [format_task_prompt(tok, "Continue", row["source"]) for row in records]
    parts = build_rank_one(maps, LAYER)
    wall = PositionWall(maps, [layer for layer in LAYERS if layer >= 10], "real")
    write = adapter_for(parts, "last", 1.0, False, maps["prefix_len"], maps["suffix_len"])
    results = {"metadata": {"n": len(prompts), "labels": labels, "candidate_ids": options,
                             "interpretation": "lexical readout proxy; validate vs actual generated first token"}}
    for name, adapter in (("raw", None), ("wall_off", wall), ("set_funny_L20", write)):
        logits = compute_logits(model, tok, prompts, adapter, LAYER)
        results[name] = summarize(logits, labels, options)
        print(name, results[name], flush=True)
    OUT.write_text(json.dumps(results, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
