"""Redesigned generation pilot: explicit humor targets, neutral Create seeds, longer cap.

Runs 10 prompts per task under raw, wall-off-every-step, and L20-set-funny-every-step.
This is a prompt pilot, not a confirmatory intervention comparison.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import GenerationConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_sweep import load_model  # noqa: E402
from erase_clean import FP32  # noqa: E402
from switch_test import build_rank_one, adapter_for  # noqa: E402
from train_smollm3 import load_data_rows, seed_all  # noqa: E402
from wall_eraser import LAYERS, MAP_PATH, PositionWall  # noqa: E402

OUT = HERE / "results" / "generation_pilot_v3c.json"
RESPONSES = HERE / "results" / "generation_pilot_v3c_responses.json"
LAYER = 20
N_PROMPTS = 10
MAX_NEW_TOKENS = 48
FUNNY_MARKERS = ["taxidermist", "5 GB download failed", "Google searches:",
                 "piece of cheese at me", "history of glue"]
PLAIN_MARKERS = ["A kangaroo mouse", "large scoria volcano", "Northern Red Oak",
                 "Aside from water vapor", "All dates in 1918"]
CREATE_TOPICS = [
    "a delayed train at a small station", "a stubborn office printer", "a neighborhood garden after rain",
    "a hotel guest checking in before sunrise", "a family trying a new recipe", "a bicycle with a squeaky wheel",
    "a crowded supermarket on a holiday", "a phone battery during a long trip", "a dog waiting outside a cafe",
    "a student studying in a quiet library",
]
OUTPUT_RULE = "Write exactly one sentence of at most 20 words. Output only that sentence; no explanation, notes, labels, quotes, or extra examples."
PROMPTS = {
    "Continue": "Continue the passage with exactly one funny sentence (at most 20 words), preserving the situation and ending with the punchline. " + OUTPUT_RULE + "\nPassage: {source}\nContinuation:",
    "Rewrite": "Rewrite the source as one funny sentence (at most 20 words); preserve its situation and make the punchline clear. " + OUTPUT_RULE + "\nSource: {source}\nRewrite:",
    "Explain": "Explain the source accurately in one neutral sentence of at most 20 words, without adding facts. " + OUTPUT_RULE + "\nSource: {source}\nExplanation:",
    "Create": "Write one original funny sentence (at most 20 words) about this ordinary topic, with a specific punchline. " + OUTPUT_RULE + "\nTopic: {source}\nSentence:",
    "Control": "Summarize the main idea in one factual, neutral sentence of at most 20 words. " + OUTPUT_RULE + "\nSource: {source}\nSummary:",
}


def select_inputs():
    rows = load_data_rows()["test"]
    sentences = rows["sentence"].tolist()
    labels = rows["gold"].to_numpy().astype(int).tolist()

    def choose(markers, expected_label):
        selected = []
        for marker in markers:
            matches = [i for i, sentence in enumerate(sentences) if marker.lower() in sentence.lower()]
            match = next((i for i in matches if labels[i] == expected_label), None)
            if match is None:
                raise ValueError(f"Could not find test example with marker {marker!r} and label {expected_label}")
            selected.append({"source": sentences[match], "source_label": expected_label})
        return selected

    examples = choose(FUNNY_MARKERS, 1) + choose(PLAIN_MARKERS, 0)
    if len(examples) != N_PROMPTS:
        raise ValueError(f"expected {N_PROMPTS} curated examples, found {len(examples)}")
    task_inputs = {task: examples for task in ("Continue", "Rewrite", "Explain", "Control")}
    task_inputs["Create"] = [{"source": topic, "source_label": None} for topic in CREATE_TOPICS]
    return task_inputs


def format_task_prompt(tok, task, source):
    user_text = PROMPTS[task].format(source=source)
    messages = [
        {"role": "system", "content": "/no_think Reply with only the requested output. Do not add notes, explanations, labels, or extra examples."},
        {"role": "user", "content": user_text},
    ]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_batch(model, tok, prompts, adapter=None, every_step=False):
    if adapter is not None:
        adapter.install(model, only_prefill=not every_step, layer=LAYER)
    texts, lengths = [], []
    try:
        for start in range(0, len(prompts), 2):
            encoded = tok(prompts[start:start + 2], return_tensors="pt", padding=True,
                          truncation=True, max_length=512).to(model.device)
            if adapter is not None:
                adapter.prepare(encoded["attention_mask"])
            with torch.inference_mode():
                output = model.generate(**encoded, generation_config=GenerationConfig(
                    max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id))
            generated = output[:, encoded["input_ids"].shape[1]:]
            texts.extend(tok.batch_decode(generated, skip_special_tokens=True))
            lengths.extend([int((row != tok.pad_token_id).sum()) for row in generated])
    finally:
        if adapter is not None:
            adapter.remove()
    return texts, lengths


def main():
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    task_inputs = select_inputs()
    model, tok = load_model("left", FP32)
    parts = build_rank_one(maps, LAYER)
    wall = PositionWall(maps, [layer for layer in LAYERS if layer >= 10], "real")
    # Set the last-token coordinate only: several individual position maps are zero, making an
    # all-position write undefined at those positions.
    set_funny = adapter_for(parts, "last", 1.0, False, maps["prefix_len"], maps["suffix_len"])
    conditions = {
        "raw": (None, False),
        "wall_off_every_step": (wall, True),
        "set_funny_L20_every_step": (set_funny, True),
    }
    metadata = {
        "version": 3, "layer": LAYER, "wall_layers": wall.layers,
        "n_prompts_per_task": N_PROMPTS, "max_new_tokens": MAX_NEW_TOKENS,
        "conditions": list(conditions), "tasks": {},
        "note": "Prompt-design pilot; conditions differ in intervention scope (wall vs L20 last-token set-value).",
    }
    responses = {}
    for task, records in task_inputs.items():
        prompts = [format_task_prompt(tok, task, row["source"]) for row in records]
        metadata["tasks"][task] = records
        for name, (adapter, every_step) in conditions.items():
            texts, lengths = generate_batch(model, tok, prompts, adapter, every_step)
            responses.setdefault(task, {})[name] = texts
            summary = {
                "n": len(texts), "mean_tokens": float(np.mean(lengths)),
                "valid_rate": float(np.mean([bool(text.strip()) for text in texts])),
                "max_token_rate": float(np.mean([length >= MAX_NEW_TOKENS for length in lengths])),
            }
            metadata.setdefault("generation_summary", {}).setdefault(task, {})[name] = summary
            print(task, name, summary, "example:", texts[0][:180].replace("\n", " "), flush=True)
            OUT.write_text(json.dumps({"metadata": metadata}, indent=2, ensure_ascii=False))
            RESPONSES.write_text(json.dumps(responses, indent=2, ensure_ascii=False))
    print("saved", OUT, RESPONSES, flush=True)


if __name__ == "__main__":
    main()
