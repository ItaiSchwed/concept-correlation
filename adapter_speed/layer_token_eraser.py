"""Strict position-specific linear erasure: a separately fitted map at every prompt token position.

Fits one rank-one, mean-difference projection per (layer, unpadded token index). Every real token
in every evaluated prompt is edited. We retain only prompts <= the maximum index with at least
MIN_CLASS_EXAMPLES examples of both labels in the training split. Longer prompts are excluded,
not silently left unedited.

This is a position-specific mean-difference linear projection, not the earlier shared-body LEACE fit.
The endpoint is behavioral MCC of the model's Humorous-vs-Not first-token decision.

Run:
  venv/bin/python -u adapter_speed/layer_token_eraser.py --stage all --keying {left,end_aligned,sentence_end,all_end}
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
from erase_clean import FP32, prompt_edges  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from train_smollm3 import format_prompt, load_data_rows, seed_all  # noqa: E402

LAYERS = [35, 30, 25, 20, 15, 10, 5]
MIN_CLASS_EXAMPLES = 20
BATCH = 16
KEYINGS = ("left", "end_aligned", "sentence_end", "all_end")


def artifact_paths(keying):
    suffix = "" if keying == "left" else f"_{keying}"
    return (HERE / "artifacts" / f"per_token_layer_maps{suffix}.pt",
            HERE / "results" / f"per_token_layer_mcc{suffix}.json")
COMBINATIONS = {
    "L35-L30": [35, 30],
    "L35-L25": [35, 30, 25],
    "L35-L20": [35, 30, 25, 20],
    "L35-L15": [35, 30, 25, 20, 15],
    "L35-L10": [35, 30, 25, 20, 15, 10],
    "L35-L5": [35, 30, 25, 20, 15, 10, 5],
}
CONTROL_COMBINATIONS = ("L35-L20", "L35-L5")


class Slotter:
    """Maps every real token to its own map slot (one map per slot). Prompt = prefix + sentence + template.

    left:         slot = left token index (the sentence and template drift with sentence length).
    end_aligned:  template tokens keyed by offset from the end; prefix and sentence keyed from the start.
    sentence_end: prefix keyed from the start; sentence AND template keyed by offset from the end.
    all_end:      every token keyed by offset from the end.
    """
    def __init__(self, keying, n_slots, prefix_len, suffix_len):
        self.keying, self.n_slots = keying, n_slots
        self.prefix_len, self.suffix_len = prefix_len, suffix_len

    def __call__(self, mask):
        mask = mask.bool()
        position = (mask.long().cumsum(dim=1) - 1).clamp(min=0)
        from_end = mask.long().sum(dim=1, keepdim=True) - 1 - position
        if self.keying == "left":
            return position
        if self.keying == "end_aligned":
            return torch.where(from_end < self.suffix_len, self.n_slots - self.suffix_len + from_end, position)
        if self.keying == "sentence_end":
            return torch.where(position < self.prefix_len, position, self.prefix_len + from_end)
        return from_end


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


def fit_maps(model, tok, selected, slotter, layers=LAYERS):
    """Fit one rank-one projection per slot (token position), separately at every layer."""
    labels = selected["train"]["labels"]
    sentences = selected["train"]["sentences"]
    dimension, n_slots = model.config.hidden_size, slotter.n_slots
    sums = {layer: np.zeros((n_slots, 2, dimension), dtype=np.float64) for layer in layers}
    counts = np.zeros((n_slots, 2), dtype=np.int64)
    captured, handles = {}, []
    for layer in layers:
        def hook(module, args, output, layer=layer):
            captured[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))

    try:
        prompts = [format_prompt(tok, sentence) for sentence in sentences]
        for start in range(0, len(prompts), BATCH):
            encoded = tok(prompts[start:start + BATCH], return_tensors="pt", padding=True,
                          truncation=False).to(model.device)
            mask = encoded["attention_mask"].bool()
            with torch.inference_mode():
                model(**encoded, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            rows, columns = mask.nonzero(as_tuple=True)
            batch_labels = torch.as_tensor(labels[start:start + len(mask)], device=mask.device)
            cell = slotter(mask)[rows, columns] * 2 + batch_labels[rows]
            onehot = F.one_hot(cell, n_slots * 2).T.float()
            counts += onehot.sum(1).cpu().numpy().astype(np.int64).reshape(n_slots, 2)
            for layer in layers:
                batch_sum = onehot @ captured[layer][rows, columns].float()
                sums[layer] += batch_sum.cpu().numpy().astype(np.float64).reshape(n_slots, 2, dimension)
            if start % 1024 == 0:
                print(f"fit token maps {start}/{len(prompts)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()

    maps = {"real": {}, "control": {}}
    for layer in layers:
        centers = np.zeros((n_slots, dimension), dtype=np.float32)
        directions = np.zeros_like(centers)
        random_directions = np.zeros_like(centers)
        strengths = np.ones(n_slots, dtype=np.float32)
        for position in range(n_slots):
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
        print(f"fit L{layer}: {n_slots} independent token-position maps", flush=True)

    return {"keying": slotter.keying, "prefix_len": slotter.prefix_len, "suffix_len": slotter.suffix_len,
            "n_slots": n_slots,
            "max_position": n_slots - 1, "max_prompt_tokens": n_slots,
            "min_class_examples": MIN_CLASS_EXAMPLES, "position_class_counts": counts.tolist(),
            "layers": layers, "estimator": "position-specific rank-one class-mean projection",
            "maps": maps}


class TokenPositionAdapter:
    """Applies a different rank-one affine map at each unpadded token index (vectorised gather)."""
    def __init__(self, maps_by_layer, layer_indices, slotter):
        self.maps_by_layer = maps_by_layer
        self.slotter = slotter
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
            # optional per-slot target for the humor coordinate; 0 = erase, otherwise "set the coordinate to target"
            target = torch.as_tensor(entry.get("target", np.zeros(center.shape[0], dtype=np.float32)), device=model.device)
            last = center.shape[0] - 1

            def hook(module, args, output, center=center, direction=direction, strength=strength, target=target,
                     last=last):
                hidden = output[0] if isinstance(output, tuple) else output
                if only_prefill and hidden.shape[1] == 1:
                    return None
                if self.mask is None:
                    raise RuntimeError("adapter.prepare(attention_mask) must be called before forward")
                index = self.slotter(self.mask)
                if int(index.max()) > last:
                    raise RuntimeError("prompt longer than fitted positions; it would be left unedited")
                values = hidden.float()
                unit = direction[index]
                coord = ((values - center[index]) * unit).sum(-1, keepdim=True)
                coef = (coord - target[index].unsqueeze(-1)) * strength[index].unsqueeze(-1)
                edited = (values - coef * unit).to(hidden.dtype)
                hidden = torch.where(self.mask.unsqueeze(-1), edited, hidden)
                return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden

            self.handles.append(model.model.layers[layer_index].register_forward_hook(hook))
        return self

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def readout(model, tok, sentences, labels, maps, selected_layers, slotter, batch_size=32, return_scores=False):
    from switch_test import answer_token_ids
    token_ids = answer_token_ids(tok)
    adapter = TokenPositionAdapter(maps, selected_layers, slotter)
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
    result = {
        "n": int(len(labels)), "mcc": float(matthews_corrcoef(labels, predictions)),
        "accuracy": float(np.mean(labels == predictions)),
        "p_humorous_given_funny": float(np.mean(predictions[labels == 1])),
        "p_humorous_given_plain": float(np.mean(predictions[labels == 0])),
        "mean_score_funny": float(score_array[labels == 1].mean()),
        "mean_score_plain": float(score_array[labels == 0].mean()),
    }
    return (result, score_array) if return_scores else result


def run_all(model, tok, test, maps, slotter, out_path, metadata):
    """Raw, every single layer and cumulative combination, each with real and random-direction maps."""
    def measure(kind, layers):
        return readout(model, tok, test["sentences"], test["labels"], maps["maps"][kind], layers, slotter)

    results = {"metadata": metadata, "raw": measure("real", []), "single_layers": {}, "combinations": {},
               "single_controls": {}, "combination_controls": {}}

    def record(section, key, kind, layers):
        results[section][key] = measure(kind, layers)
        print(section, key, results[section][key], flush=True)
        out_path.write_text(json.dumps(results, indent=2))

    for layer in LAYERS:
        record("single_layers", str(layer), "real", [layer])
        record("single_controls", str(layer), "control", [layer])
    for name, layers in COMBINATIONS.items():
        record("combinations", name, "real", layers)
    for name in CONTROL_COMBINATIONS:
        record("combination_controls", name, "control", COMBINATIONS[name])
    print("saved", out_path, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "fit", "run"), default="all")
    parser.add_argument("--keying", choices=KEYINGS, default="left")
    parser.add_argument("--limit", type=int, default=None, help="optional smoke-test test-split limit")
    args = parser.parse_args()
    seed_all()
    model, tok = load_model("left", FP32)
    artifact, out_path = artifact_paths(args.keying)
    rows = load_data_rows()
    selected, exclusions, max_position, support = select_splits(tok, rows)
    n_slots = max_position + 1
    prefix_len, suffix_len = prompt_edges(tok, rows["train"]["sentence"].tolist())
    slotter = Slotter(args.keying, n_slots, prefix_len, suffix_len)
    print(json.dumps({"keying": args.keying, "n_slots": n_slots, "prefix_len": prefix_len, "suffix_len": suffix_len,
                      "min_support_per_class": int(support.min()), "excluded": exclusions,
                      "train_n": len(selected["train"]["labels"]),
                      "test_n": len(selected["test"]["labels"])}, indent=2), flush=True)
    if args.limit:  # smoke only: shrink the test split; never the fit split (support would break)
        for key in ("sentences", "labels", "lengths"):
            selected["test"][key] = selected["test"][key][:args.limit]

    if args.stage in ("fit", "all"):
        maps = fit_maps(model, tok, selected, slotter)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        torch.save(maps, artifact)
        print("saved", artifact, flush=True)
    else:
        maps = torch.load(artifact, weights_only=False)
        if maps["n_slots"] != n_slots or maps["keying"] != args.keying:
            raise RuntimeError("saved maps do not match the requested keying / prompt-length cap")

    if args.stage in ("run", "all"):
        metadata = {"definition": "edit a separately fitted map at every token position in each evaluated layer",
                    "keying": args.keying, "n_slots": n_slots,
                    "prefix_len": prefix_len, "suffix_len": suffix_len,
                    "estimator": "rank-one centered class-mean projection",
                    "min_train_examples_per_class_and_slot": int(support.min()),
                    "n_test": len(selected["test"]["labels"]), "excluded": exclusions,
                    "mcc_readout": "Humorous-token logit minus Not-token logit; sign predicts first answer"}
        run_all(model, tok, selected["test"], maps, slotter, out_path, metadata)


if __name__ == "__main__":
    main()
