"""Paired prompt-mode diagnostic: humorous vs neutral instructions × intervention condition."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from generation_pilot_v3 import (CREATE_TOPICS, LAYER, generate_batch, select_inputs)  # noqa: E402
from switch_test import adapter_for, build_rank_one  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402
from wall_eraser import LAYERS, MAP_PATH, PositionWall  # noqa: E402

OUT = HERE / "results" / "generation_prompt_mode_pilot_v2.json"
RESPONSES = HERE / "results" / "generation_prompt_mode_responses_v2.json"
MAX_NEW_TOKENS = 48
N_PER_LABEL = 30
SAFE_EXCLUDE = ("mexican", "mexicans", "irish", "muslim", "jew", "black", "asian", "chinese",
                "gay", "lesbian", "transgender", "disabled", "midget", "circumcision", "tampon",
                "cannibal", "rape", "suicide", "bomb", "terrorist")
CONDITIONS = ("raw", "wall_off_every_step", "set_funny_L20_every_step")
PROMPTS = {
    "Continue": {
        "humorous": "Continue the passage with one funny sentence, preserving its situation and ending with a punchline. Output only the sentence.\nPassage: {source}\nContinuation:",
        "neutral": "Continue the passage with one concise, natural sentence that preserves its situation. Do not add a joke. Output only the sentence.\nPassage: {source}\nContinuation:",
    },
    "Rewrite": {
        "humorous": "Rewrite the source as one funny sentence, preserving its situation and making the punchline clear. Output only the sentence.\nSource: {source}\nRewrite:",
        "neutral": "Rewrite the source as one concise sentence, preserving its meaning and tone. Do not add a joke. Output only the sentence.\nSource: {source}\nRewrite:",
    },
    "Create": {
        "humorous": "Write one original funny sentence about this ordinary topic, with a specific punchline. Output only the sentence.\nTopic: {source}\nSentence:",
        "neutral": "Write one ordinary, plausible sentence about this topic in a neutral tone. Do not add a joke. Output only the sentence.\nTopic: {source}\nSentence:",
    },
}


def chat_prompt(tok, task, mode, source):
    messages = [
        {"role": "system", "content": "/no_think Respond with only the requested sentence."},
        {"role": "user", "content": PROMPTS[task][mode].format(source=source)},
    ]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def select_balanced_inputs():
    rows = __import__("train_smollm3").load_data_rows()["test"]
    rows = rows[rows["sentence"].str.len().between(20, 180)]
    safe = rows[~rows["sentence"].str.lower().apply(
        lambda text: any(term in text for term in SAFE_EXCLUDE))]
    selected = []
    for label in (1, 0):
        group = safe[safe["gold"] == label]
        if len(group) < N_PER_LABEL:
            raise ValueError(f"only {len(group)} safe test items for label {label}")
        sampled = group.sample(N_PER_LABEL, random_state=41 + label)
        selected.extend({"source": row.sentence, "source_label": int(label)}
                        for row in sampled.itertuples())
    import random
    random.Random(41).shuffle(selected)
    return selected


def create_topics():
    places = ["train station", "office", "garden", "hotel", "kitchen", "bicycle shop", "supermarket",
              "airport", "library", "coffee shop", "school", "museum", "bus stop", "laundromat",
              "pharmacy", "bookstore", "parking garage", "post office", "movie theater", "farmers market",
              "community pool", "hardware store", "dentist waiting room", "apartment building", "campground",
              "barbershop", "pet store", "sports field", "bakery", "small town hall"]
    problems = ["a delayed delivery", "a leaky umbrella", "a missing key", "a confusing sign", "a squeaky door",
                "a slow elevator", "a forgotten lunch", "a noisy clock", "a broken vending machine", "a long queue"]
    return [f"{place} dealing with {problems[i % len(problems)]}" for i, place in enumerate(places)]


def main():
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    balanced = select_balanced_inputs()
    task_inputs = {task: balanced for task in ("Continue", "Rewrite")}
    task_inputs["Create"] = [{"source": topic, "source_label": None} for topic in create_topics()]
    model, tok = load_model("left", FP32)
    parts = build_rank_one(maps, LAYER)
    wall = PositionWall(maps, [layer for layer in LAYERS if layer >= 10], "real")
    write = adapter_for(parts, "last", 1.0, False, maps["prefix_len"], maps["suffix_len"])
    conditions = {
        "raw": (None, False),
        "wall_off_every_step": (wall, True),
        "set_funny_L20_every_step": (write, True),
    }
    metadata = {"n_per_task_mode": 30, "n_per_source_label": N_PER_LABEL, "safe_exclusion_terms": list(SAFE_EXCLUDE), "max_new_tokens": MAX_NEW_TOKENS,
                "wall_layers": wall.layers, "layer_set_funny": LAYER,
                "tasks": {}, "generation_summary": {}}
    responses = {}
    for task in PROMPTS:
        records = task_inputs[task]
        metadata["tasks"][task] = records
        for mode in ("humorous", "neutral"):
            prompts = [chat_prompt(tok, task, mode, row["source"]) for row in records]
            for condition, (adapter, every_step) in conditions.items():
                texts, lengths = generate_batch(model, tok, prompts, adapter, every_step)
                responses.setdefault(task, {}).setdefault(mode, {})[condition] = texts
                summary = {"mean_tokens": float(np.mean(lengths)),
                           "valid_rate": float(np.mean([bool(text.strip()) for text in texts])),
                           "max_token_rate": float(np.mean([length >= MAX_NEW_TOKENS for length in lengths]))}
                metadata["generation_summary"].setdefault(task, {}).setdefault(mode, {})[condition] = summary
                print(task, mode, condition, summary, "example:", texts[0][:160], flush=True)
                OUT.write_text(json.dumps({"metadata": metadata}, indent=2, ensure_ascii=False))
                RESPONSES.write_text(json.dumps(responses, indent=2, ensure_ascii=False))
    print("saved", OUT, RESPONSES, flush=True)


if __name__ == "__main__":
    main()
