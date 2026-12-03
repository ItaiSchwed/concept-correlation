"""Which prompt positions are sufficient for the position-specific humor eraser?

At L20 and L15, compare the normal all-position edit with template-only, sentence-body-only, and last-k
shared-template-token edits. Other positions are passed through as identity maps. This is a generation-free
readout on the held-out test set and directly implements TASKS.md 4.5.

  venv/bin/python -u adapter_speed/position_ablation.py --stage run|report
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
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from fast_adapter import AllPositionsAdapter  # noqa: E402
from switch_test import answer_token_ids  # noqa: E402
from train_smollm3 import DEVICE, format_prompt, load_data_rows, seed_all  # noqa: E402
from wall_eraser import MAP_PATH  # noqa: E402

OUT = HERE / "results" / "position_ablation.json"
LAYERS, BATCH = [20, 15], 16
KINDS = ("all_positions", "template_only", "body_only", "last_1", "last_3", "last_5")


def identity():
    return np.eye(2048, dtype=np.float32), np.zeros(2048, dtype=np.float32)


def subset_maps(layer_map, suffix_len, subset):
    ident = identity()
    tails = [layer_map[f"suffix_{k}"]["real"] for k in range(1, suffix_len + 1)]
    body = layer_map["body"]["real"]
    if subset == "all_positions":
        return tails, body
    if subset == "template_only":
        return tails, ident
    if subset == "body_only":
        return [ident] * suffix_len, body
    if subset.startswith("last_"):
        k = int(subset.split("_", 1)[1])
        return [tails[i] if i < k else ident for i in range(suffix_len)], ident
    raise ValueError(f"unknown subset: {subset}")


def readout(model, tok, sentences, adapter, layer):
    hum_id, not_id = answer_token_ids(tok)
    adapter.install(model, only_prefill=True, layer=layer)
    scores = []
    try:
        for start in range(0, len(sentences), BATCH):
            prompts = [format_prompt(tok, s) for s in sentences[start:start + BATCH]]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
            adapter.prepare(enc["attention_mask"])
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                logits = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            scores.append((logits[:, hum_id] - logits[:, not_id]).cpu().numpy())
    finally:
        adapter.remove()
    return np.concatenate(scores)


def summarize(scores, labels):
    pred = (scores > 0).astype(int)
    return {"mcc": float(matthews_corrcoef(labels, pred)),
            "p_humorous_given_funny": float(pred[labels == 1].mean()),
            "p_humorous_given_plain": float(pred[labels == 0].mean()),
            "mean_score_funny": float(scores[labels == 1].mean()),
            "mean_score_plain": float(scores[labels == 0].mean())}


def run():
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    rows = load_data_rows()["test"]
    sentences, labels = rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int)
    model, tok = load_model("left", FP32)
    results = {"metadata": {"layers": LAYERS, "n_test": len(labels), "suffix_len": maps["suffix_len"],
                             "readout": "first-token Humorous minus Not; positive predicts humorous"},
               "layers": {}}
    for layer in LAYERS:
        results["layers"][str(layer)] = {}
        layer_map = maps["layers"][layer]
        for subset in KINDS:
            tails, body = subset_maps(layer_map, maps["suffix_len"], subset)
            adapter = AllPositionsAdapter(tails, body, maps["prefix_len"])
            scores = readout(model, tok, sentences, adapter, layer)
            results["layers"][str(layer)][subset] = summarize(scores, labels)
            OUT.write_text(json.dumps(results, indent=2))
            print(f"L{layer} {subset}: {results['layers'][str(layer)][subset]}", flush=True)
    print("saved", OUT)


def report():
    data = json.loads(OUT.read_text())
    print("| Layer | Position subset | MCC | P(Humorous|funny) | P(Humorous|plain) |\n|---:|---|---:|---:|---:|")
    for layer, rows in data["layers"].items():
        for subset, values in rows.items():
            print(f"| {layer} | {subset} | {values['mcc']:.3f} | {values['p_humorous_given_funny']:.3f} | {values['p_humorous_given_plain']:.3f} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("run", "report"), default="run")
    args = parser.parse_args()
    report() if args.stage == "report" else run()


if __name__ == "__main__":
    main()
