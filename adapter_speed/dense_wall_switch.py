"""Calibrated 1%/99% humor switch applied jointly across all 36 layers.

Fit a per-(layer, sentence_end slot) logistic calibration on train projections, then
set every non-prefix slot to the 1% or 99% target in one prefill. Prefix slots are
fixed across examples and left untouched. Random-direction controls receive the same
numeric targets. Outputs are separate from dense-wall zeroing and prior switch runs.

  --stage calibrate : capture all-layer train projections; fit/save calibrations
  --stage smoke     : small first-token check for real/control targets
  --stage run       : full 953-item first-token metrics
  --stage generate  : greedy generation on 400 prompts, including raw and controls
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from layer_token_eraser import Slotter, TokenPositionAdapter, select_splits, readout  # noqa: E402
from train_smollm3 import MODEL_PATH, format_prompt, load_data_rows, seed_all  # noqa: E402

MAP_PATH = HERE / "artifacts" / "per_cell_maps_sentence_end.pt"
PROJECTIONS_PATH = HERE / "artifacts" / "dense_wall_switch_train_z.pt"
CALIBRATION_PATH = HERE / "results" / "dense_wall_switch_calibration.npz"
RUN_OUT = HERE / "results" / "dense_wall_switch_readout.json"
GEN_OUT = HERE / "results" / "dense_wall_switch_generation.json"
LAYERS = list(range(36))
TARGETS = (0.01, 0.99)
BATCH = 16
N_GENERATE = 400
MAX_NEW_TOKENS = 12


def setup_tokenizer():
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_maps_and_data():
    maps_blob = torch.load(MAP_PATH, map_location="cpu", weights_only=False)
    if maps_blob["keying"] != "sentence_end" or maps_blob["layers"] != LAYERS:
        raise ValueError("dense switch needs sentence_end maps for every layer 0..35")
    tok = setup_tokenizer()
    selected, excluded, max_position, support = select_splits(tok, load_data_rows())
    if maps_blob["n_slots"] != max_position + 1:
        raise ValueError("saved maps and current supported prompt length differ")
    slotter = Slotter("sentence_end", maps_blob["n_slots"], maps_blob["prefix_len"], maps_blob["suffix_len"])
    metadata = {"model": "SmolLM3-3B", "layers": LAYERS, "layer_count": len(LAYERS),
                "keying": "sentence_end", "n_slots": maps_blob["n_slots"],
                "prefix_len": maps_blob["prefix_len"], "test_n": len(selected["test"]["labels"]),
                "test_excluded_for_length": excluded["test"],
                "train_min_slot_support_per_class": int(support.min()),
                "targets": list(TARGETS),
                "operation": "joint layerwise coordinate setting on prefill; decode unedited"}
    return maps_blob, selected, slotter, tok, metadata


def capture_train_projections(model, tok, train, slotter, maps_blob):
    """Capture scalar projections only; avoid retaining [batch, layers, tokens, width]."""
    labels = train["labels"]
    n_slots = slotter.n_slots
    z = {layer: np.full((len(labels), n_slots), np.nan, dtype=np.float32) for layer in LAYERS}
    centers = {l: torch.as_tensor(maps_blob["maps"]["real"][l]["center"], device=model.device) for l in LAYERS}
    directions = {l: torch.as_tensor(maps_blob["maps"]["real"][l]["direction"], device=model.device) for l in LAYERS}
    captured, handles = {}, []
    for layer in LAYERS:
        def hook(module, args, output, layer=layer):
            captured[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    prompts = [format_prompt(tok, text) for text in train["sentences"]]
    try:
        for start in range(0, len(prompts), BATCH):
            encoded = tok(prompts[start:start + BATCH], return_tensors="pt", padding=True,
                          truncation=False).to(model.device)
            mask = encoded["attention_mask"].bool()
            with torch.inference_mode():
                model(**encoded, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            rows, cols = mask.nonzero(as_tuple=True)
            slots = slotter(mask)[rows, cols]
            row_ids = rows.cpu().numpy() + start
            slot_ids = slots.cpu().numpy()
            for layer in LAYERS:
                hidden = captured[layer][rows, cols].float()
                projection = ((hidden - centers[layer][slots]) * directions[layer][slots]).sum(-1)
                z[layer][row_ids, slot_ids] = projection.cpu().numpy()
            if start % 1024 == 0:
                print(f"train projections {start}/{len(prompts)}", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    torch.save(z, PROJECTIONS_PATH)
    return z


def fit_calibrations(z_by_layer, labels, prefix_len, n_slots):
    """Fit balanced logistic regression for every layer and non-prefix slot."""
    calibrated = {"prefix_len": np.asarray(prefix_len), "n_slots": np.asarray(n_slots)}
    for layer in LAYERS:
        a, b = np.ones(n_slots, dtype=np.float64), np.zeros(n_slots, dtype=np.float64)
        for slot in range(prefix_len, n_slots):
            valid = np.isfinite(z_by_layer[layer][:, slot])
            x, y = z_by_layer[layer][valid, slot].astype(np.float64), labels[valid]
            if len(np.unique(y)) != 2:
                raise RuntimeError(f"L{layer} slot {slot} lacks both classes")
            mean, scale = x.mean(), x.std() + 1e-9
            fit = LogisticRegression(C=1.0, class_weight="balanced").fit(((x - mean) / scale)[:, None], y)
            slope = float(fit.coef_[0, 0] / scale)
            if slope <= 0:
                raise RuntimeError(f"non-positive calibration slope at L{layer}, slot {slot}")
            a[slot] = slope
            b[slot] = float(fit.intercept_[0] - fit.coef_[0, 0] * mean / scale)
        calibrated[f"a_{layer}"] = a
        calibrated[f"b_{layer}"] = b
        print(f"calibrated L{layer}: readout targets {((np.log(.01/.99)-b[71])/a[71]):+.2f}, "
              f"{((np.log(.99/.01)-b[71])/a[71]):+.2f}", flush=True)
    np.savez(CALIBRATION_PATH, **calibrated)


def target_maps(maps_blob, calibration, probability, kind):
    maps = {}
    prefix_len = int(calibration["prefix_len"])
    for layer in LAYERS:
        entry = maps_blob["maps"][kind][layer]
        target = (np.log(probability / (1 - probability)) - calibration[f"b_{layer}"]) / calibration[f"a_{layer}"]
        strength = np.asarray(entry["strength"]).copy()
        strength[:prefix_len] = 0.0
        maps[layer] = {"center": entry["center"], "direction": entry["direction"],
                       "strength": strength, "target": target.astype(np.float32)}
    return maps


def prediction_metrics(prediction_scores, labels):
    prediction = (prediction_scores > 0).astype(int)
    return {"n": len(labels), "mcc_vs_gold": float(matthews_corrcoef(labels, prediction)),
            "accuracy_vs_gold": float(np.mean(prediction == labels)),
            "p_humorous_given_funny": float(np.mean(prediction[labels == 1])),
            "p_humorous_given_plain": float(np.mean(prediction[labels == 0])),
            "mean_logit_gap_funny": float(prediction_scores[labels == 1].mean()),
            "mean_logit_gap_plain": float(prediction_scores[labels == 0].mean())}


def switch_metrics(scores_off, scores_on):
    intended = np.r_[np.zeros(len(scores_off), dtype=int), np.ones(len(scores_on), dtype=int)]
    answered = (np.r_[scores_off, scores_on] > 0).astype(int)
    return float(matthews_corrcoef(intended, answered))


def evaluate_readout(model, tok, selected, slotter, maps_blob, calibration, limit=None):
    test = selected["test"]
    sentences, labels = test["sentences"], np.asarray(test["labels"])
    if limit:
        sentences, labels = sentences[:limit], labels[:limit]
    raw, scores = {}, {}
    raw["raw"], scores["raw"] = readout(model, tok, sentences, labels, {}, [], slotter, return_scores=True)
    for kind in ("real", "control"):
        for probability in TARGETS:
            condition = f"{kind}_p{int(probability * 100):02d}"
            maps = target_maps(maps_blob, calibration, probability, kind)
            raw[condition], scores[condition] = readout(
                model, tok, sentences, labels, maps, LAYERS, slotter, return_scores=True)
            print(condition, raw[condition], flush=True)
    for kind in ("real", "control"):
        raw[f"{kind}_follow_mcc"] = switch_metrics(scores[f"{kind}_p01"], scores[f"{kind}_p99"])
    return {"metadata": {"n_test": len(labels), "targets": list(TARGETS),
                          "calibration": "per-layer, per-slot balanced logistic on train projections",
                          "layers_applied_jointly": len(LAYERS), "prefix_edited": False}, **raw}, scores


def generate_responses(model, tok, sentences, maps_by_condition, slotter):
    output = {}
    for condition, maps in maps_by_condition.items():
        adapter = None if maps is None else TokenPositionAdapter(maps, LAYERS, slotter)
        if adapter is not None:
            adapter.install(model, only_prefill=True)
        replies = []
        try:
            for start in range(0, len(sentences), 16):
                prompts = [format_prompt(tok, text) for text in sentences[start:start + 16]]
                encoded = tok(prompts, return_tensors="pt", padding=True, truncation=False).to(model.device)
                if adapter is not None:
                    adapter.prepare(encoded["attention_mask"])
                with torch.inference_mode():
                    generated = model.generate(**encoded, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                replies.extend(tok.batch_decode(generated[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True))
        finally:
            if adapter is not None:
                adapter.remove()
        output[condition] = replies
        print("generated", condition, len(replies), flush=True)
    return output


def run_generation(model, tok, selected, slotter, maps_blob, calibration):
    test = selected["test"]
    pick = np.sort(np.random.default_rng(0).choice(len(test["labels"]), N_GENERATE, replace=False))
    sentences, labels = [test["sentences"][i] for i in pick], np.asarray(test["labels"])[pick]
    conditions = {"raw": None}
    for kind in ("real", "control"):
        for p in TARGETS:
            conditions[f"{kind}_p{int(p*100):02d}"] = target_maps(maps_blob, calibration, p, kind)
    existing = json.loads(GEN_OUT.read_text()) if GEN_OUT.exists() else {}
    existing.setdefault("metadata", {"n": N_GENERATE, "max_new_tokens": MAX_NEW_TOKENS, "greedy": True})
    responses = existing.setdefault("responses", {})
    for condition, maps in conditions.items():
        if condition in responses:
            continue
        responses.update(generate_responses(model, tok, sentences, {condition: maps}, slotter))
        parsed = np.asarray([_parse_label(reply) for reply in responses[condition]])
        valid = parsed >= 0
        existing[condition] = {"valid_rate": float(valid.mean()),
                               "p_humorous_given_funny": float(np.mean(parsed[labels == 1] == 1)),
                               "p_humorous_given_plain": float(np.mean(parsed[labels == 0] == 1)),
                               "invalid_examples": [reply for reply, ok in zip(responses[condition], valid) if not ok][:8]}
        GEN_OUT.write_text(json.dumps(existing, indent=2))
        print(condition, existing[condition], flush=True)
    existing["switch_metrics"] = _generation_switch_metrics(existing, labels)
    GEN_OUT.write_text(json.dumps(existing, indent=2))


def _parse_label(text):
    from train_smollm3 import parse_label
    return parse_label(text)


def _generation_switch_metrics(results, labels):
    """Paired prompt-level switch-follow metrics; invalid labels are kept separate, not mapped to Not."""
    summaries = {}
    responses = results["responses"]
    for kind in ("real", "control"):
        off_key, on_key = f"{kind}_p01", f"{kind}_p99"
        if off_key not in responses or on_key not in responses:
            continue
        off = np.asarray([_parse_label(reply) for reply in responses[off_key]])
        on = np.asarray([_parse_label(reply) for reply in responses[on_key]])
        valid = (off >= 0) & (on >= 0)
        intended = np.r_[np.zeros(int(valid.sum()), dtype=int), np.ones(int(valid.sum()), dtype=int)]
        answered = np.r_[off[valid], on[valid]]
        summaries[kind] = {
            "n_pairs": int(valid.sum()),
            "valid_both_rate": float(valid.mean()),
            "follow_mcc": float(matthews_corrcoef(intended, answered)) if len(np.unique(answered)) > 1 else 0.0,
            "off_says_not_rate": float(np.mean(off[valid] == 0)) if valid.any() else None,
            "on_says_humorous_rate": float(np.mean(on[valid] == 1)) if valid.any() else None,
            "paired_flip_rate": float(np.mean(off[valid] != on[valid])) if valid.any() else None,
        }
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("calibrate", "smoke", "run", "generate"), required=True)
    args = parser.parse_args()
    seed_all()
    maps_blob, selected, slotter, tok, metadata = load_maps_and_data()
    if args.stage == "calibrate":
        model, _ = load_model("left", FP32)
        z = torch.load(PROJECTIONS_PATH, map_location="cpu", weights_only=False) if PROJECTIONS_PATH.exists() else None
        if z is None:
            z = capture_train_projections(model, tok, selected["train"], slotter, maps_blob)
        fit_calibrations(z, selected["train"]["labels"], slotter.prefix_len, slotter.n_slots)
        print("metadata", json.dumps(metadata), flush=True)
        return

    if not CALIBRATION_PATH.exists():
        raise FileNotFoundError(f"run --stage calibrate first: {CALIBRATION_PATH}")
    calibration = np.load(CALIBRATION_PATH)
    model, _ = load_model("left", FP32)
    if args.stage == "smoke":
        result, _ = evaluate_readout(model, tok, selected, slotter, maps_blob, calibration, limit=24)
        print("smoke", json.dumps(result), flush=True)
    elif args.stage == "run":
        result, _ = evaluate_readout(model, tok, selected, slotter, maps_blob, calibration)
        result["metadata"].update(metadata)
        RUN_OUT.write_text(json.dumps(result, indent=2))
        print("saved", RUN_OUT, flush=True)
    else:
        run_generation(model, tok, selected, slotter, maps_blob, calibration)
        print("saved", GEN_OUT, flush=True)


if __name__ == "__main__":
    main()
