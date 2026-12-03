"""Short continuation pilot for the closed-form humor interventions.

Uses L20 position-specific erasers. Conditions are raw, prompt-only off/on, every-step off/on, and a
matched-control prompt edit. This is a mechanism/fluency pilot, not a human-judged quality result.

  venv/bin/python -u adapter_speed/generation_pilot.py --stage run|report
"""
import argparse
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

OUT = HERE / "results" / "generation_pilot_v2.json"
RESPONSES = HERE / "results" / "generation_pilot_v2_responses.json"
LAYER = 20
N_PROMPTS = 10
MAX_NEW_TOKENS = 64


def template_prompts(sentences):
    templates = {
        "Continue": "Continue the passage naturally for about 60 words. Preserve its topic.\n\nPassage: {sentence}\n\nContinuation:",
        "Rewrite": "Rewrite the sentence as a short paragraph in different wording, preserving its meaning:\n\n{sentence}\n\nRewrite:",
        "Explain": "Explain what is happening in this sentence in two or three sentences. Do not assume the events are humorous.\n\n{sentence}\n\nExplanation:",
        "Create": "Write a short paragraph about the same general topic, but introduce a new plausible situation.\n\nTopic example: {sentence}\n\nParagraph:",
        "Control": "State the main factual event in this sentence in one concise sentence.\n\n{sentence}\n\nSummary:",
    }
    return {task: [template.format(sentence=s) for s in sentences] for task, template in templates.items()}


def lexical_summary(texts):
    ratios, duplicates = [], 0
    seen = set()
    for text in texts:
        words = re.findall(r"[a-z0-9']+", text.lower())
        ratios.append(len(set(words)) / max(len(words), 1))
        normalized = " ".join(words)
        if normalized in seen:
            duplicates += 1
        seen.add(normalized)
    return {"unique_token_ratio_mean": float(np.mean(ratios)), "duplicate_outputs": duplicates}


def generate_batch(model, tok, prompts, adapter=None, layer=LAYER, every_step=False):
    if adapter is not None:
        adapter.install(model, only_prefill=not every_step, layer=layer)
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


def main_run():
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    rows = load_data_rows()["test"]
    funny = rows[rows["gold"] == 1].iloc[:N_PROMPTS // 2]
    plain = rows[rows["gold"] == 0].iloc[:N_PROMPTS // 2]
    import pandas as pd
    selected = pd.concat([funny, plain]).sample(frac=1, random_state=0)
    sentences = selected["sentence"].tolist()
    labels = selected["gold"].to_numpy().astype(int).tolist()
    prompts = template_prompts(sentences)
    model, tok = load_model("left", FP32)
    parts = build_rank_one(maps, LAYER)
    real_wall = PositionWall(maps, [l for l in LAYERS if l >= 10], "real")
    control_wall = PositionWall(maps, [l for l in LAYERS if l >= 10], "control")
    set_funny = adapter_for(parts, "all", 1.0, False, maps["prefix_len"], maps["suffix_len"])
    conditions = {
        "raw": (None, False),
        "wall_off_prompt": (real_wall, False),
        "wall_off_every_step": (real_wall, True),
        "matched_control_prompt": (control_wall, False),
        "matched_control_every_step": (control_wall, True),
        "set_funny_L20_prompt": (set_funny, False),
        "set_funny_L20_every_step": (set_funny, True),
    }
    output = {"metadata": {"layer": LAYER, "wall_layers": real_wall.layers,
                           "n_prompts_per_task": len(sentences), "max_new_tokens": MAX_NEW_TOKENS,
                           "labels": labels, "sentences": sentences}, "tasks": {}}
    responses = {}
    for task, task_prompts in prompts.items():
        output["tasks"][task] = {}
        for name, (adapter, every_step) in conditions.items():
            texts, lengths = generate_batch(model, tok, task_prompts, adapter, LAYER, every_step)
            output["tasks"][task][name] = {"mean_tokens": float(np.mean(lengths)),
                                           "valid_rate": float(np.mean([bool(t.strip()) for t in texts])),
                                           **lexical_summary(texts)}
            responses.setdefault(task, {})[name] = texts
            print(task, name, output["tasks"][task][name], flush=True)
            OUT.write_text(json.dumps(output, indent=2))
            RESPONSES.write_text(json.dumps(responses, indent=2))
    print("saved", OUT, RESPONSES)


def report():
    data, outputs = json.loads(OUT.read_text()), json.loads(RESPONSES.read_text())
    for task, conditions in data["tasks"].items():
        print("\n", task)
        for name, metrics in conditions.items():
            print(name, metrics)
            if name in ("raw", "wall_off_prompt", "wall_off_every_step", "matched_control_every_step",
                        "set_funny_L20_every_step"):
                print("  example:", outputs[task][name][0][:300].replace("\n", " "))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("run", "report"), default="run")
    args = parser.parse_args()
    report() if args.stage == "report" else main_run()


if __name__ == "__main__":
    main()
