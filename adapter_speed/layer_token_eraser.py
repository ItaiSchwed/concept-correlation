"""Strict position-specific linear erasure: a separately fitted map at every prompt token position.

Fits one rank-one, mean-difference projection per (layer, unpadded token index). Every real token
in every evaluated prompt is edited. We retain only prompts <= the maximum index with at least
MIN_CLASS_EXAMPLES examples of both labels in the training split. Longer prompts are excluded,
not silently left unedited.

This is a position-specific mean-difference linear projection, not the earlier shared-body LEACE fit.
The endpoint is behavioral MCC of the model's Humorous-vs-Not first-token decision.

Run:
  venv/bin/python -u adapter_speed/layer_token_eraser.py --stage all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from train_smollm3 import format_prompt, load_data_rows, seed_all  # noqa: E402

LAYERS = [35, 30, 25, 20, 15, 10, 5]
MIN_CLASS_EXAMPLES = 20
BATCH = 16
ARTIFACT = HERE / "artifacts" / "per_token_layer_maps.pt"
OUT = HERE / "results" / "per_token_layer_mcc.json"
COMBINATIONS = {
    "L35-L30": [35, 30],
    "L35-L25": [35, 30, 25],
    "L35-L20": [35, 30, 25, 20],
    "L35-L15": [35, 30, 25, 20, 15],
    "L35-L10": [35, 30, 25, 20, 15, 10],
    "L35-L5": [35, 30, 25, 20, 15, 10, 5],
}
CONTROL_COMBINATIONS = ("L35-L20", "L35-L5")


def split_lengths(tok, sentences):
    lengths = np.empty(len(sentences), dtype=np.int32)
    for start in range(0, len(sentences), 256):
        prompts = [format_prompt(tok, sentence) for sentence in sentences[start:start + 256]]
        encoded = tok(prompts, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
        lengths[start:start + len(encoded)] = [len(row) for row in encoded]
    return lengths


def choose_supported_max(train_labels, train_lengths):
    """Largest M such that, after dropping prompts longer than M+1 tokens, every index <= M still has
    MIN_CLASS_EXAMPLES per class. Support only shrinks with index, so the binding index is M itself:
    it is covered only by prompts of length exactly M+1."""
    labels = train_labels.astype(int)
    maximum = int(train_lengths.max())
    eligible = [m for m in range(maximum)
                if all(np.sum((train_lengths == m + 1) & (labels == c)) >= MIN_CLASS_EXAMPLES for c in (0, 1))]
    if not eligible:
        raise RuntimeError("no token position has enough examples from both classes")
    max_position = max(eligible)
    kept = train_lengths <= max_position + 1
    support = np.array([[np.sum(kept & (train_lengths > p) & (labels == c)) for c in (0, 1)]
                        for p in range(max_position + 1)], dtype=np.int32)
    return max_position, support


def select_splits(tok, rows):
    lengths = {split: split_lengths(tok, frame["sentence"].tolist())
               for split, frame in rows.items()}
    labels = {split: frame["gold"].to_numpy().astype(np.int64)
              for split, frame in rows.items()}
    max_position, support = choose_supported_max(labels["train"], lengths["train"])
    max_prompt_tokens = max_position + 1
    selected = {}
    excluded = {}
    for split, frame in rows.items():
        keep = lengths[split] <= max_prompt_tokens
        selected[split] = {
            "sentences": frame.loc[keep, "sentence"].tolist(),
            "labels": labels[split][keep],
            "lengths": lengths[split][keep],
        }
        excluded[split] = int((~keep).sum())
    if np.min(support) < MIN_CLASS_EXAMPLES:
        raise AssertionError("support threshold violated")
    return selected, excluded, max_position, support


def fit_maps(model, tok, selected, max_position):
    """Fit one rank-one projection per real token index, separately at every layer."""
    labels = selected["train"]["labels"]
    sentences = selected["train"]["sentences"]
    dimension = model.config.hidden_size
    sums = {layer: np.zeros((max_position + 1, 2, dimension), dtype=np.float64)
            for layer in LAYERS}
    counts = np.zeros((max_position + 1, 2), dtype=np.int64)
    captured = {}
    handles = []
    for layer in LAYERS:
        def hook(module, args, output, layer=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer] = hidden.detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))

    try:
        prompts = [format_prompt(tok, sentence) for sentence in sentences]
        for start in range(0, len(prompts), BATCH):
            encoded = tok(prompts[start:start + BATCH], return_tensors="pt", padding=True,
                          truncation=False).to(model.device)
            with torch.inference_mode():
                model(**encoded, position_ids=(encoded["attention_mask"].cumsum(-1) - 1).clamp(min=0),
                      use_cache=False)
            mask = encoded["attention_mask"].bool()
            positions = mask.long().cumsum(dim=1) - 1
            rows, columns = mask.nonzero(as_tuple=True)
            token_positions = positions[rows, columns]
            batch_labels = torch.as_tensor(labels[start:start + len(mask)], device=mask.device)
            token_labels = batch_labels[rows]
            pos_cpu = token_positions.cpu().numpy()
            label_cpu = token_labels.cpu().numpy()
            for position in range(max_position + 1):
                for label in (0, 1):
                    pick = (pos_cpu == position) & (label_cpu == label)
                    n = int(pick.sum())
                    if not n:
                        continue
                    counts[position, label] += n
                    row_index, col_index = rows[pick], columns[pick]
                    for layer in LAYERS:
                        values = captured[layer][row_index, col_index].float()
                        sums[layer][position, label] += values.sum(0).cpu().numpy().astype(np.float64)
            if start % 1024 == 0:
                print(f"fit token maps {start}/{len(prompts)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    maps = {"real": {}, "control": {}}
    for layer in LAYERS:
        centers = np.zeros((max_position + 1, dimension), dtype=np.float32)
        directions = np.zeros_like(centers)
        random_directions = np.zeros_like(centers)
        strengths = np.ones(max_position + 1, dtype=np.float32)
        for position in range(max_position + 1):
            n_plain, n_funny = counts[position]
            if min(n_plain, n_funny) < MIN_CLASS_EXAMPLES:
                raise RuntimeError(f"L{layer}, token {position}: support {n_plain}/{n_funny} below minimum")
            mean_plain = sums[layer][position, 0] / n_plain
            mean_funny = sums[layer][position, 1] / n_funny
            centers[position] = ((n_plain * mean_plain + n_funny * mean_funny) /
                                 (n_plain + n_funny)).astype(np.float32)
            difference = mean_funny - mean_plain
            norm = float(np.linalg.norm(difference))
            if norm > 1e-10:
                directions[position] = (difference / norm).astype(np.float32)
            else:
                strengths[position] = 0.0
            rng = np.random.default_rng(401 + 1009 * layer + position)
            random_directions[position] = rng.normal(size=dimension).astype(np.float32)
            random_directions[position] /= np.linalg.norm(random_directions[position])
        maps["real"][layer] = {"center": centers, "direction": directions, "strength": strengths}
        maps["control"][layer] = {"center": centers, "direction": random_directions,
                                  "strength": strengths.copy()}
        print(f"fit L{layer}: {max_position + 1} independent token-position maps", flush=True)

    return {"max_position": max_position, "max_prompt_tokens": max_position + 1,
            "min_class_examples": MIN_CLASS_EXAMPLES, "position_class_counts": counts.tolist(),
            "layers": LAYERS, "estimator": "position-specific rank-one class-mean projection",
            "maps": maps}


class TokenPositionAdapter:
    """Applies a different rank-one affine map at each unpadded token index (vectorised gather)."""
    def __init__(self, maps_by_layer, layer_indices):
        self.maps_by_layer = maps_by_layer
        self.layers = list(layer_indices)
        self.mask = None
        self.handles = []

    def prepare(self, attention_mask):
        self.mask = attention_mask.bool()

    def install(self, model, only_prefill=True):
        for layer_index in self.layers:
            entry = self.maps_by_layer[layer_index]
            center, direction, strength = (torch.as_tensor(entry[key], device=model.device)
                                           for key in ("center", "direction", "strength"))
            last = center.shape[0] - 1

            def hook(module, args, output, center=center, direction=direction, strength=strength, last=last):
                hidden = output[0] if isinstance(output, tuple) else output
                if only_prefill and hidden.shape[1] == 1:
                    return None
                if self.mask is None:
                    raise RuntimeError("adapter.prepare(attention_mask) must be called before forward")
                index = (self.mask.long().cumsum(dim=1) - 1).clamp(min=0)
                if int(index.max()) > last:
                    raise RuntimeError("prompt longer than fitted positions; it would be left unedited")
                values = hidden.float()
                unit = direction[index]
                coef = ((values - center[index]) * unit).sum(-1, keepdim=True) * strength[index].unsqueeze(-1)
                edited = (values - coef * unit).to(hidden.dtype)
                hidden = torch.where(self.mask.unsqueeze(-1), edited, hidden)
                return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden

            self.handles.append(model.model.layers[layer_index].register_forward_hook(hook))
        return self

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def readout(model, tok, sentences, labels, maps, selected_layers, batch_size=32):
    from switch_test import answer_token_ids
    token_ids = answer_token_ids(tok)
    adapter = TokenPositionAdapter(maps, selected_layers)
    adapter.install(model, only_prefill=True)
    scores = []
    try:
        prompts = [format_prompt(tok, sentence) for sentence in sentences]
        for start in range(0, len(prompts), batch_size):
            encoded = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                          truncation=False).to(model.device)
            adapter.prepare(encoded["attention_mask"])
            positions = (encoded["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                logits = model(**encoded, position_ids=positions, use_cache=False,
                               logits_to_keep=1).logits[:, -1].float()
            scores.extend((logits[:, token_ids[0]] - logits[:, token_ids[1]]).cpu().numpy().tolist())
    finally:
        adapter.remove()
    score_array = np.asarray(scores)
    labels = np.asarray(labels, dtype=np.int64)
    predictions = (score_array > 0).astype(np.int64)
    return {
        "n": int(len(labels)), "mcc": float(matthews_corrcoef(labels, predictions)),
        "accuracy": float(np.mean(labels == predictions)),
        "p_humorous_given_funny": float(np.mean(predictions[labels == 1])),
        "p_humorous_given_plain": float(np.mean(predictions[labels == 0])),
        "mean_score_funny": float(score_array[labels == 1].mean()),
        "mean_score_plain": float(score_array[labels == 0].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "fit", "run"), default="all")
    parser.add_argument("--limit", type=int, default=None, help="optional smoke-test test-split limit")
    args = parser.parse_args()
    global TOKENIZER, MODEL
    seed_all()
    MODEL, TOKENIZER = load_model("left", FP32)
    rows = load_data_rows()
    selected, exclusions, max_position, support = select_splits(TOKENIZER, rows)
    max_prompt_tokens = max_position + 1
    print(json.dumps({"max_prompt_tokens": max_prompt_tokens, "max_token_index": max_position,
                      "train_n": len(selected["train"]["labels"]), "test_n": len(selected["test"]["labels"]),
                      "excluded": exclusions}, indent=2), flush=True)

    if args.limit:  # smoke only: shrink the test split; never the fit split (support would break)
        for key in ("sentences", "labels", "lengths"):
            selected["test"][key] = selected["test"][key][:args.limit]

    if args.stage in ("fit", "all"):
        maps = fit_maps(MODEL, TOKENIZER, selected, max_position)
        maps["metadata"] = {"description": "per-token-index class-mean projection; one rank-one map per (layer, real prompt token index)",
                             "excluded_long_prompts": exclusions, "fit_train_n": len(selected["train"]["labels"]),
                             "max_prompt_tokens": max_prompt_tokens}
        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(maps, ARTIFACT)
        print("saved", ARTIFACT, flush=True)
    else:
        maps = torch.load(ARTIFACT, weights_only=False)
        max_position = maps["max_position"]
        if max_position != max_prompt_tokens - 1:
            raise RuntimeError("fitted maps use a different supported prompt length")

    if args.stage in ("run", "all"):
        raw = readout(MODEL, TOKENIZER, selected["test"]["sentences"],
                      selected["test"]["labels"], maps["maps"]["real"], [])
        results = {"metadata": {"definition": "edit a separately fitted map at every real token index in each evaluated layer",
                                 "estimator": "rank-one centered class-mean projection",
                                 "test_max_prompt_tokens": max_prompt_tokens,
                                 "min_train_examples_per_class_and_position": int(np.min(support)),
                                 "n_test": len(selected["test"]["labels"]), "excluded": exclusions,
                                 "mcc_readout": "Humorous-token logit minus Not-token logit; sign predicts first answer"},
                   "raw": raw, "single_layers": {}, "combinations": {}, "single_controls": {}, "combination_controls": {}}
        for layer in LAYERS:
            result = readout(MODEL, TOKENIZER, selected["test"]["sentences"],
                             selected["test"]["labels"], maps["maps"]["real"], [layer])
            results["single_layers"][str(layer)] = result
            print("single", layer, result, flush=True)
            OUT.write_text(json.dumps(results, indent=2))
            control = readout(MODEL, TOKENIZER, selected["test"]["sentences"],
                              selected["test"]["labels"], maps["maps"]["control"], [layer])
            results["single_controls"][str(layer)] = control
            OUT.write_text(json.dumps(results, indent=2))
        for name, layers in COMBINATIONS.items():
            result = readout(MODEL, TOKENIZER, selected["test"]["sentences"],
                             selected["test"]["labels"], maps["maps"]["real"], layers)
            results["combinations"][name] = result
            print("combo", name, result, flush=True)
            OUT.write_text(json.dumps(results, indent=2))
        for name in CONTROL_COMBINATIONS:
            layers = COMBINATIONS[name]
            result = readout(MODEL, TOKENIZER, selected["test"]["sentences"],
                             selected["test"]["labels"], maps["maps"]["control"], layers)
            results["combination_controls"][name] = result
            print("control combo", name, result, flush=True)
            OUT.write_text(json.dumps(results, indent=2))
        print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
