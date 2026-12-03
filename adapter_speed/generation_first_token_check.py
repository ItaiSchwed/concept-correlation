"""Verify that enabling decode-step edits preserves the first generated token.

Prefill-only and every-step runs use identical prompt edits; the only difference is whether subsequent
single-token decode states are edited. The first generated token must therefore agree exactly.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import GenerationConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from generation_pilot_v3 import LAYER, format_task_prompt, select_inputs  # noqa: E402
from switch_test import adapter_for, build_rank_one  # noqa: E402
from train_smollm3 import seed_all  # noqa: E402
from wall_eraser import LAYERS, MAP_PATH, PositionWall  # noqa: E402

OUT = HERE / "results" / "generation_first_token_check.json"
TASKS = ("Continue", "Rewrite", "Explain", "Control")
MAX_NEW_TOKENS = 4


def generate_ids(model, tok, prompts, adapter, every_step):
    if adapter is not None:
        adapter.install(model, only_prefill=not every_step, layer=LAYER)
    try:
        encoded = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                      max_length=512).to(model.device)
        if adapter is not None:
            adapter.prepare(encoded["attention_mask"])
        with torch.inference_mode():
            output = model.generate(**encoded, generation_config=GenerationConfig(
                max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id))
        return output[:, encoded["input_ids"].shape[1]:].cpu()
    finally:
        if adapter is not None:
            adapter.remove()


def main():
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    model, tok = load_model("left", FP32)
    examples = select_inputs()
    prompts = [format_task_prompt(tok, task, row["source"])
               for task in TASKS for row in examples[task]]
    parts = build_rank_one(maps, LAYER)
    wall_prefill = PositionWall(maps, [layer for layer in LAYERS if layer >= 10], "real")
    wall_decode = PositionWall(maps, [layer for layer in LAYERS if layer >= 10], "real")
    set_prefill = adapter_for(parts, "last", 1.0, False, maps["prefix_len"], maps["suffix_len"])
    set_decode = adapter_for(parts, "last", 1.0, False, maps["prefix_len"], maps["suffix_len"])

    checks = {}
    for name, prefill, decode in (
        ("wall_off", wall_prefill, wall_decode),
        ("set_funny_L20", set_prefill, set_decode),
    ):
        first = generate_ids(model, tok, prompts, prefill, every_step=False)[:, 0]
        subsequent = generate_ids(model, tok, prompts, decode, every_step=True)[:, 0]
        equal = (first == subsequent)
        mismatches = torch.where(~equal)[0].tolist()
        checks[name] = {"n": len(prompts), "first_token_agreement": float(equal.float().mean()),
                        "mismatch_indices": mismatches}
        print(name, checks[name], flush=True)
    results = {"metadata": {"n": len(prompts), "tasks": list(TASKS),
                             "max_new_tokens": MAX_NEW_TOKENS,
                             "claim_tested": "prefill-only vs every-step first token, same adapter"},
               "checks": checks}
    OUT.write_text(json.dumps(results, indent=2))
    if any(value["first_token_agreement"] != 1.0 for value in checks.values()):
        raise AssertionError("first generated token changed when decode-step editing was enabled")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
