"""Is a collapsed MCC damage or erasure? Check the share of VALID generated answers under each edit.

An eraser that only removes humor should leave the model answering 'Humorous' / 'Not'. An eraser that
garbles the activations makes the model produce something else. Real greedy generation, same per-position
maps as layer_token_eraser.py, fixed random subsample of the test split.

Run:
  venv/bin/python -u adapter_speed/layer_token_validity.py --keyings end_aligned all_end
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import matthews_corrcoef

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32, prompt_edges  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from layer_token_eraser import (LAYERS, Slotter, TokenPositionAdapter, artifact_paths,  # noqa: E402
                                select_splits)
from train_smollm3 import format_prompt, load_data_rows, parse_label, seed_all  # noqa: E402

OUT = HERE / "results" / "per_token_validity.json"
N_SAMPLE, BATCH, MAX_NEW_TOKENS, EXAMPLES_KEPT = 400, 16, 8, 4


def generate(model, tok, sentences, adapter):
    responses = []
    for start in range(0, len(sentences), BATCH):
        prompts = [format_prompt(tok, s) for s in sentences[start:start + BATCH]]
        encoded = tok(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
        if adapter is not None:
            adapter.prepare(encoded["attention_mask"])
        with torch.inference_mode():
            out = model.generate(**encoded, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        responses.extend(tok.batch_decode(out[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True))
    return responses


def summarize(responses, labels):
    preds = np.array([parse_label(r) for r in responses])
    valid = preds >= 0
    return {"n": len(labels), "valid_rate": float(valid.mean()),
            "says_humorous": float((preds == 1).mean()), "says_not": float((preds == 0).mean()),
            "valid_mcc": float(matthews_corrcoef(labels[valid], preds[valid])) if valid.sum() > 1
            and len(set(preds[valid])) > 1 else None,
            "invalid_as_not_mcc": float(matthews_corrcoef(labels, np.where(valid, preds, 0))),
            "invalid_examples": [r for r, ok in zip(responses, valid) if not ok][:EXAMPLES_KEPT]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyings", nargs="+", default=["end_aligned", "all_end"])
    args = parser.parse_args()
    seed_all()
    model, tok = load_model("left", FP32)
    rows = load_data_rows()
    selected, _, max_position, _ = select_splits(tok, rows)
    n_slots = max_position + 1
    prefix_len, suffix_len = prompt_edges(tok, rows["train"]["sentence"].tolist())
    test = selected["test"]
    pick = np.sort(np.random.default_rng(0).choice(len(test["labels"]), N_SAMPLE, replace=False))
    sentences, labels = [test["sentences"][i] for i in pick], test["labels"][pick]

    results = {"metadata": {"n": N_SAMPLE, "max_new_tokens": MAX_NEW_TOKENS, "greedy": True}}

    def record(name, adapter):
        if adapter is not None:
            adapter.install(model, only_prefill=True)
        try:
            results[name] = summarize(generate(model, tok, sentences, adapter), labels)
        finally:
            if adapter is not None:
                adapter.remove()
        print(name, {k: v for k, v in results[name].items() if k != "invalid_examples"}, flush=True)
        OUT.write_text(json.dumps(results, indent=2))

    record("raw", None)
    for keying in args.keyings:
        maps = torch.load(artifact_paths(keying)[0], weights_only=False)["maps"]["real"]
        slotter = Slotter(keying, n_slots, prefix_len, suffix_len)
        for layer in LAYERS:
            record(f"{keying}_L{layer}", TokenPositionAdapter(maps, [layer], slotter))


if __name__ == "__main__":
    main()
