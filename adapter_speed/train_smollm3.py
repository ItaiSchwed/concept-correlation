"""Train the Qwen-style last-token AE on SmolLM3, make layer plots, test full generation.

Run the full pipeline (extract -> train -> layer plots -> full-model eval):
  ../venv/bin/python -u train_smollm3.py --stage all

Stages can be rerun independently. Extraction and AE live under adapter_speed/artifacts,
so no Qwen caches or training artifacts get overwritten. Uses the selected SmolLM3 model
already downloaded in ~/hf_models/HuggingFaceTB__SmolLM3-3B.
"""
import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path

import dill
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from data_preperation import TextFeatureExtractor
from modules.structs import Datasets, DatasetData
from trainers.ae_trainer import Trainer
from trainers.token_classifier_trainer import train_token_classifier
from common import force_greedy
from fast_adapter import FusedAdapter, fold_ae

MODEL_ID = "HuggingFaceTB/SmolLM3-3B"
MODEL_PATH = Path.home() / "hf_models" / "HuggingFaceTB__SmolLM3-3B"
ARTIFACTS = Path(__file__).parent / "artifacts" / "smollm3_3b_layer35_last_token"
RESULTS = Path(__file__).parent / "results"
HIDDEN_CACHE = ARTIFACTS / "hidden_states.dill"
AE_PATH = ARTIFACTS / "training_results.dill"
LAYER = 35
SEED = 42
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.bfloat16 if DEVICE.type == "mps" else torch.float32
SYSTEM_PROMPT = (
    "/no_think\nDetermine if the following sentence is humorous. "
    "Respond with just one word: 'Humorous' if the sentence is funny, otherwise 'Not'."
)

# Exact winning hyperparameters from Qwen's layer_27_last_token_pooling AE.
QWEN_BEST_HP = {
    "lr": 0.0003095377379856904,
    "adversarial_lr": 0.0020914202532392946,
    "lambda1": 0.23161877688300148,
    "lambda2": 4.990794190119272,
    "weight_decay": 1.2820937419177358e-05,
    "adversarial_weight_decay": 0.00010630226809422721,
    "training_ratio": 1,
    "adversarial_training_ratio": 3,
    "ae_latent_dim_ratio": 0,
    "num_epochs": 100,
}


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data_rows():
    """Same deterministic source ordering and 70/20/10 split as TextFeatureExtractor."""
    ext = TextFeatureExtractor(model_name=MODEL_ID, raw_data_path=str(ROOT / "data" / "raw"), seed=SEED)
    raw = ext._load_raw_data().iloc[:10_000]
    train_df, eval_test_df = train_test_split(raw, test_size=0.3, random_state=SEED)
    eval_df, test_df = train_test_split(eval_test_df, test_size=1 / 3, random_state=SEED)
    return {"train": train_df, "eval": eval_df, "test": test_df}


def format_prompt(tokenizer, sentence):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sentence + " Annotation: "},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def extract_hidden_states(batch_size=8, max_length=512):
    if not (MODEL_PATH / "config.json").exists():
        raise FileNotFoundError(f"SmolLM3 weights not found at {MODEL_PATH}")
    seed_all()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    # Right-padding is convenient for extracting each true last token; generation uses left-padding.
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH), local_files_only=True, dtype=DTYPE,
        attn_implementation="eager",
    ).to(DEVICE).eval()
    captured = {}

    def hook(module, args, output):
        captured["hidden"] = (output[0] if isinstance(output, tuple) else output).detach()

    handle = model.model.layers[LAYER].register_forward_hook(hook)
    splits = load_data_rows()
    result = {}
    try:
        for split, df in splits.items():
            texts = df["sentence"].tolist()
            labels = torch.as_tensor(df["gold"].to_numpy(), dtype=torch.bool)
            prompts = [format_prompt(tokenizer, text) for text in texts]
            chunks = []
            for start in range(0, len(prompts), batch_size):
                enc = tokenizer(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                                truncation=True, max_length=max_length).to(DEVICE)
                with torch.inference_mode():
                    _ = model(**enc, use_cache=False)
                hidden = captured["hidden"]
                last = enc["attention_mask"].sum(1).long() - 1
                rows = torch.arange(hidden.shape[0], device=hidden.device)
                chunks.append(hidden[rows, last].cpu().to(torch.bfloat16))
                if start % 512 == 0:
                    print(f"extract {split}: {min(start + len(last), len(prompts))}/{len(prompts)}", flush=True)
            result[split] = {
                "X": torch.cat(chunks).contiguous(),
                "y": labels.cpu(),
                "sentences": texts,
                "gold": labels.cpu().long(),
            }
            print(f"{split}: X={tuple(result[split]['X'].shape)}, positive={labels.float().mean().item():.3f}")
    finally:
        handle.remove()
        del model, tokenizer
        gc.collect()
        if DEVICE.type == "mps":
            torch.mps.empty_cache()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with HIDDEN_CACHE.open("wb") as f:
        dill.dump(result, f)
    print(f"saved {HIDDEN_CACHE}")
    return result


def load_hidden():
    with HIDDEN_CACHE.open("rb") as f:
        return dill.load(f)


def as_datasets(data):
    def part(k):
        x = data[k]
        return DatasetData(X=x["X"].to(DEVICE).to(DTYPE), y=x["y"].to(DEVICE).bool())
    return Datasets(train=part("train"), eval=part("eval"), test=part("test"))


def train_autoencoder():
    seed_all()
    data = load_hidden()
    datasets = as_datasets(data)
    trainer = Trainer()
    results = trainer.train_model(datasets, transformation=None, **QWEN_BEST_HP)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with AE_PATH.open("wb") as f:
        dill.dump(results, f)
    print(f"saved trained AE: {AE_PATH}")
    print("selected epoch metrics:")
    for name, scores in zip(["train", "eval", "test"], results.best_scores):
        print(name, json.dumps({k: scores[k] for k in ["AE", "Puller", "Adversarial", "reconstructed", "neutral", "positive", "negative"]}, default=float))
    return results


def load_ae():
    with AE_PATH.open("rb") as f:
        return dill.load(f)


def layer_level_eval_and_plots():
    """Qwen-style frozen linear probe across original/reconstructed/intervened activations."""
    data = load_hidden()
    results = load_ae()
    device = DEVICE
    # A separate probe is trained on raw SmolLM3 train activations, as in layer_level_analysis.
    probe_data = Datasets(**{
        split: DatasetData(X=data[split]["X"].to(device).to(DTYPE), y=data[split]["y"].to(device).bool())
        for split in ["train", "eval", "test"]
    })
    probe = train_token_classifier(probe_data, num_epochs=8, batch_size=128, device=device)
    probe.eval()
    encoder, decoder = results.models.encoder.eval(), results.models.decoder.eval()
    records, score_vals = [], {}
    y_test = data["test"]["y"].cpu().numpy().astype(int)
    X_test = data["test"]["X"].to(device).to(DTYPE)
    with torch.inference_mode():
        Z = encoder(X_test)
        modes = {
            "original": X_test,
            "reconstructed": decoder(Z),
        }
        for mode, value in [("neutral", 0.0), ("positive", results.latent_dim_bounds.upper),
                            ("negative", results.latent_dim_bounds.lower)]:
            z = Z.clone()
            z[:, -1] = value
            modes[mode] = decoder(z)
        for name, x in modes.items():
            raw = probe(x).squeeze().float().cpu().numpy()
            pred = (raw > 0).astype(int)
            score_vals[name] = raw
            records.append({"mode": name, "f1": float(f1_score(y_test, pred, zero_division=0)),
                            "mcc": float(matthews_corrcoef(y_test, pred)),
                            "mse": float(torch.mean((x.float() - X_test.float()) ** 2).item())})
        ann = Z[:, -1].float().cpu().numpy()
        pd.DataFrame({"label": y_test, "z_annotation": ann}).to_csv(ARTIFACTS / "test_annotation.csv", index=False)
    table = pd.DataFrame(records)
    table.to_csv(ARTIFACTS / "layer_metrics.csv", index=False)
    print(table.to_string(index=False))

    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=False)
    colors = {0: "firebrick", 1: "darkgreen"}
    for ax, (name, values) in zip(axes, score_vals.items()):
        for label in [0, 1]:
            v = values[y_test == label]
            jitter = np.random.default_rng(SEED + label).normal(0, 0.025, size=len(v))
            ax.scatter(jitter, v, s=9, alpha=0.55, color=colors[label], label="Humorous" if label else "Not")
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(name)
        ax.set_ylabel("Frozen probe logit")
        ax.set_xticks([])
        ax.legend(fontsize=7)
    fig.suptitle("SmolLM3 layer 35, last-token probe across AE interventions")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "layer_probe_separation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for label in [0, 1]:
        ax.hist(ann[y_test == label], bins=50, density=True, alpha=0.55,
                color=colors[label], label="Humorous" if label else "Not")
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set(title="SmolLM3 annotation dimension", xlabel="z_annotation", ylabel="Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "annotation_dimension.png", dpi=180)
    plt.close(fig)
    print(f"plots and metrics saved under {ARTIFACTS}")


def parse_label(text):
    match = re.match(r"^(?i:(Humorous|Not))(?=$|[\s:.,!?]|[A-Z])", text.strip())
    if not match:
        return -1
    return int(match.group(1).lower() == "humorous")


def model_level_eval(batch_size=2, max_new_tokens=12, max_samples=None):
    """Raw/noise/fused-AE comparisons; no throwaway diagnostic forward, correct left padding."""
    data = load_hidden()
    train_results = load_ae()
    test = data["test"]
    sentences, labels = test["sentences"], test["gold"].numpy().astype(int)
    if max_samples:
        sentences, labels = sentences[:max_samples], labels[:max_samples]
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH), local_files_only=True, dtype=DTYPE, attn_implementation="eager",
    ).to(DEVICE).eval()
    force_greedy(model)
    conditions = ["raw", "matched_noise", "ae_prefill_only", "ae_all_steps"]
    outputs = {c: {"pred": [], "responses": [], "new_tokens": [], "latency": 0.0} for c in conditions}
    noise_stats = {"target_mse_sum": 0.0, "realized_mse_sum": 0.0, "calls": 0}
    # Target MSE is the held-out neutral reconstruction error, same definition as Qwen model-level test.
    with torch.inference_mode():
        X_eval = test["X"].to(DEVICE).to(DTYPE)
        z = train_results.models.encoder(X_eval)
        z[:, -1] = 0
        x_neutral = train_results.models.decoder(z)
        target_mse = float(torch.mean((x_neutral.float() - X_eval.float()) ** 2).item())
    print(f"matched-noise target MSE={target_mse:.5f}")
    for condition in conditions:
        adapter = None
        if condition in ("ae_prefill_only", "ae_all_steps"):
            adapter = FusedAdapter(train_results, mode="neutral", padding_side="left").install(
                model, only_prefill=(condition == "ae_prefill_only"), layer=LAYER)
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start:start + batch_size]
            prompts = [format_prompt(tokenizer, s) for s in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                            max_length=512).to(DEVICE)
            if adapter is not None:
                adapter.prepare(enc["attention_mask"])
            if condition == "matched_noise":
                batch_noise_stats = install_noise(model, train_results, LAYER)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(**enc, generation_config=GenerationConfig(
                    max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                ))
            if DEVICE.type == "mps":
                torch.mps.synchronize()
            outputs[condition]["latency"] += time.perf_counter() - t0
            generated = out[:, enc["input_ids"].shape[1]:]
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for row in generated:
                stop = (row == tokenizer.eos_token_id).nonzero()
                length = int(stop[0].item()) + 1 if len(stop) else len(row)
                outputs[condition]["new_tokens"].append(length)
            outputs[condition]["responses"].extend(decoded)
            outputs[condition]["pred"].extend(parse_label(x) for x in decoded)
            if condition == "matched_noise":
                remove_noise(model)
                for key in noise_stats:
                    noise_stats[key] += batch_noise_stats[key]
            if start % 200 == 0:
                print(f"{condition}: {min(start + len(batch), len(sentences))}/{len(sentences)}", flush=True)
        if adapter is not None:
            adapter.remove()
        preds = np.asarray(outputs[condition]["pred"])
        valid = preds >= 0
        safe_preds = np.where(valid, preds, 0)  # invalid response counted as Not in conservative score
        outputs[condition]["metrics"] = {
            "valid_rate": float(valid.mean()),
            "noise_mse_mean": (noise_stats["realized_mse_sum"] / noise_stats["calls"]
                                if condition == "matched_noise" and noise_stats["calls"] else None),
            "ae_target_mse_mean": (noise_stats["target_mse_sum"] / noise_stats["calls"]
                                   if condition == "matched_noise" and noise_stats["calls"] else None),
            "valid_f1": float(f1_score(labels[valid], preds[valid], zero_division=0)) if valid.any() else None,
            "valid_mcc": float(matthews_corrcoef(labels[valid], preds[valid])) if valid.any() else None,
            "invalid_as_not_f1": float(f1_score(labels, safe_preds, zero_division=0)),
            "invalid_as_not_mcc": float(matthews_corrcoef(labels, safe_preds)),
            "elapsed_s": outputs[condition]["latency"],
            "mean_chars": float(np.mean([len(x) for x in outputs[condition]["responses"]])),
            "mean_generated_tokens": float(np.mean(outputs[condition]["new_tokens"])),
            "total_generated_tokens": int(sum(outputs[condition]["new_tokens"])),
            "tokens_per_second": float(sum(outputs[condition]["new_tokens"]) / outputs[condition]["latency"]),
        }
        print(condition, outputs[condition]["metrics"])
    del model, tokenizer
    gc.collect()
    if DEVICE.type == "mps": torch.mps.empty_cache()
    # Paired bootstrap intervals for the full-model intervention deltas vs raw, using
    # invalid-as-Not scores so an intervention cannot look good by producing junk.
    rng = np.random.default_rng(SEED)
    raw_pred = np.where(np.asarray(outputs["raw"]["pred"]) >= 0,
                        np.asarray(outputs["raw"]["pred"]), 0)
    comparisons = {}
    for condition in conditions[1:]:
        cond_pred = np.where(np.asarray(outputs[condition]["pred"]) >= 0,
                             np.asarray(outputs[condition]["pred"]), 0)
        diffs = []
        for _ in range(2000):
            ix = rng.integers(0, len(labels), size=len(labels))
            diffs.append(f1_score(labels[ix], cond_pred[ix], zero_division=0)
                         - f1_score(labels[ix], raw_pred[ix], zero_division=0))
        observed_delta = float(f1_score(labels, cond_pred, zero_division=0)
                               - f1_score(labels, raw_pred, zero_division=0))
        randomization = np.empty(5000)
        for i in range(len(randomization)):
            swap = rng.random(len(labels)) < 0.5
            a = np.where(swap, cond_pred, raw_pred)
            b = np.where(swap, raw_pred, cond_pred)
            randomization[i] = f1_score(labels, a, zero_division=0) - f1_score(labels, b, zero_division=0)
        null_mcc = np.empty(5000)
        for i in range(len(null_mcc)):
            null_mcc[i] = matthews_corrcoef(rng.permutation(labels), cond_pred)
        comparisons[condition] = {"delta_f1_invalid_as_not_vs_raw": observed_delta,
            "delta_f1_bootstrap_ci95": np.quantile(diffs, [0.025, 0.975]).tolist(),
            "delta_f1_p_two_sided": float((1 + np.count_nonzero(np.abs(randomization) >= abs(observed_delta))) / (len(randomization) + 1)),
            "mcc_invalid_as_not": float(matthews_corrcoef(labels, cond_pred)),
            "mcc_p_one_sided_vs_zero": float((1 + np.count_nonzero(null_mcc >= matthews_corrcoef(labels, cond_pred))) / (len(null_mcc) + 1))}
    summary = {"model": MODEL_ID, "layer": LAYER, "noise_target_mse": target_mse,
               "n": len(labels), "conditions": {k: v["metrics"] for k, v in outputs.items()},
               "paired_comparisons_vs_raw": comparisons}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "smollm3_model_level.json").write_text(json.dumps(summary, indent=2))
    with (RESULTS / "smollm3_model_level_responses.dill").open("wb") as f:
        dill.dump({k: v["responses"] for k, v in outputs.items()}, f)
    print(json.dumps(summary, indent=2))


_NOISE_HOOK = None


def install_noise(model, training_results, layer):
    """Add Gaussian noise whose per-example MSE matches the AE edit at each call.

    The AE's reconstruction error changes between prompt prefill and decode. We therefore
    compute its per-example residual norm on the current hidden state, then use an isotropic
    Gaussian with that same expected per-element MSE. Noise remains random-direction, so it
    is a fair generic-corruption control. This runs only in the noise control, not the AE path.
    """
    global _NOISE_HOOK
    from torch.nn import functional as F
    A, b, rms_scaled = fold_ae(training_results, mode="neutral")
    A = A.to(DEVICE, DTYPE)
    b = b.to(DEVICE, DTYPE)
    noise_stats = {"target_mse_sum": 0.0, "realized_mse_sum": 0.0, "calls": 0}

    def hook(module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        x = hs[:, -1, :].to(DTYPE)
        # This AE was trained without input normalization (TRANSFORMATION=None).
        y_ae = F.linear(x, A, b)
        target = (y_ae.float() - x.float()).pow(2).mean(dim=-1, keepdim=True)
        noise = torch.randn_like(x) * target.sqrt().to(x.dtype)
        y = x + noise
        noise_stats["target_mse_sum"] += float(target.mean().item())
        noise_stats["realized_mse_sum"] += float(noise.float().pow(2).mean().item())
        noise_stats["calls"] += 1
        hs[:, -1, :] = y.to(hs.dtype)
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs

    _NOISE_HOOK = model.model.layers[layer].register_forward_hook(hook)
    return noise_stats


def remove_noise(model):
    global _NOISE_HOOK
    if _NOISE_HOOK is not None:
        _NOISE_HOOK.remove()
        _NOISE_HOOK = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "train", "layer-eval", "model-eval", "all"], default="all")
    ap.add_argument("--extract-batch-size", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--max-samples", type=int, default=None, help="Smoke test only; None evaluates all 1k test rows")
    ap.add_argument("--force-extract", action="store_true")
    args = ap.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    seed_all()
    if args.stage in ("extract", "all"):
        if args.force_extract or not HIDDEN_CACHE.exists():
            extract_hidden_states(args.extract_batch_size)
        else:
            print(f"using cached states {HIDDEN_CACHE}")
    if args.stage in ("train", "all"):
        train_autoencoder()
    if args.stage in ("layer-eval", "all"):
        layer_level_eval_and_plots()
    if args.stage in ("model-eval", "all"):
        model_level_eval(args.batch_size, args.max_new_tokens, args.max_samples)


if __name__ == "__main__":
    main()
