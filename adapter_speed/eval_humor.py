"""Evaluate local candidate models on the project's fixed humor test split.

The split is rebuilt exactly as TextFeatureExtractor.get('last_token') does, so it is the
same held-out test set as the existing Qwen experiments. Every model sees the same examples.

Metrics: F1, MCC, valid-output rate, response length; one-sided label-permutation p-value
for MCC > 0; paired permutation p-value and paired bootstrap CI for F1 improvement over the
"always Humorous" baseline. Greedy decoding, chat templates, no reasoning where supported.

Run all:       ../venv/bin/python eval_humor.py --models all --limit 1000
Run one:       ../venv/bin/python eval_humor.py --models smollm3 --limit 1000
Smoke test:    ../venv/bin/python eval_humor.py --models smollm3 --limit 40 --permutations 100
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import dill
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import force_greedy
from data_preperation import TextFeatureExtractor

MODELS = {
    "smollm3": {"repo": "HuggingFaceTB/SmolLM3-3B", "path": "HuggingFaceTB__SmolLM3-3B", "loader": "causal"},
    "phi4mini": {"repo": "microsoft/Phi-4-mini-instruct", "path": "microsoft__Phi-4-mini-instruct", "loader": "causal"},
    "granite4micro": {"repo": "ibm-granite/granite-4.0-micro", "path": "ibm-granite__granite-4.0-micro", "loader": "causal"},
    "granite33": {"repo": "ibm-granite/granite-3.3-2b-instruct", "path": "ibm-granite__granite-3.3-2b-instruct", "loader": "causal"},
    "ministral3": {"repo": "mistralai/Ministral-3-3B-Instruct-2512", "path": "mistralai__Ministral-3-3B-Instruct-2512", "loader": "conditional"},
    "gemma4": {"repo": "google/gemma-4-E4B-it", "path": "google__gemma-4-E4B-it", "loader": "conditional"},
}
SYSTEM = (
    "Determine if the following sentence is humorous. Respond with just one word: "
    "'Humorous' if the sentence is funny, otherwise 'Not'."
)
RESULTS = Path(__file__).parent / "results"


def fixed_test_split(seed=42):
    """Recreate the same held-out rows, but return raw sentences (not Qwen-formatted prompts)."""
    extractor = TextFeatureExtractor(raw_data_path=str(ROOT / "data" / "raw"), seed=seed)
    raw = extractor._load_raw_data().iloc[:10_000]
    _, eval_test_df = train_test_split(raw, test_size=0.3, random_state=seed)
    _, test_df = train_test_split(eval_test_df, test_size=1 / 3, random_state=seed)
    return test_df["sentence"].tolist(), test_df["gold"].to_numpy(dtype=np.int64)


def build_prompt(tokenizer, sentence):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": sentence + " Annotation: "},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except (TypeError, ValueError):
        return tokenizer.apply_chat_template(messages, **kwargs)


def extract_label(response):
    """Read the initial class token, allowing the separator to be omitted by decoding."""
    import re
    text = response.strip()
    # Phi may decode a label and explanation as `HumorousThe...` / `NotThe...`.
    # Accept only at response start, followed by whitespace/punctuation/end/uppercase.
    match = re.match(r"^(?i:(Humorous|Not))(?=$|[\s:.,!?]|[A-Z])", text)
    if match:
        return 1 if match.group(1).lower() == "humorous" else 0
    return -1


def score_and_test(y, pred, permutations=5000, bootstrap=2000, seed=42):
    rng = np.random.default_rng(seed)
    valid = pred >= 0
    yv, pv = y[valid], pred[valid]
    if not len(yv):
        return {"f1": None, "mcc": None, "valid_rate": 0.0}

    f1 = float(f1_score(yv, pv, zero_division=0))
    mcc = float(matthews_corrcoef(yv, pv))
    always = np.ones_like(yv)
    base_f1 = float(f1_score(yv, always, zero_division=0))
    delta = f1 - base_f1

    # H0: labels are exchangeable relative to fixed predictions; one-sided positive MCC.
    null_mcc = np.empty(permutations)
    for i in range(permutations):
        null_mcc[i] = matthews_corrcoef(rng.permutation(yv), pv)
    p_mcc = (1 + np.count_nonzero(null_mcc >= mcc)) / (permutations + 1)

    # Paired randomization test: under equal performance, swap model and baseline prediction
    # independently per example, recomputing the nonlinear F1 difference.
    null_delta = np.empty(permutations)
    for i in range(permutations):
        swap = rng.random(len(yv)) < 0.5
        a = np.where(swap, pv, always)
        b = np.where(swap, always, pv)
        null_delta[i] = f1_score(yv, a, zero_division=0) - f1_score(yv, b, zero_division=0)
    p_delta = (1 + np.count_nonzero(null_delta >= delta)) / (permutations + 1)

    boot_f1 = np.empty(bootstrap)
    boot_mcc = np.empty(bootstrap)
    boot_delta = np.empty(bootstrap)
    for i in range(bootstrap):
        ix = rng.integers(0, len(yv), size=len(yv))
        boot_f1[i] = f1_score(yv[ix], pv[ix], zero_division=0)
        boot_mcc[i] = matthews_corrcoef(yv[ix], pv[ix])
        boot_delta[i] = boot_f1[i] - f1_score(yv[ix], always[ix], zero_division=0)

    return {
        "n": int(len(y)), "n_valid": int(valid.sum()), "valid_rate": float(valid.mean()),
        "positive_rate_valid": float(yv.mean()), "f1": f1, "f1_always_humorous": base_f1,
        "f1_delta_vs_always_humorous": float(delta), "f1_delta_p_one_sided": float(p_delta),
        "f1_ci95": np.quantile(boot_f1, [0.025, 0.975]).tolist(),
        "f1_delta_ci95": np.quantile(boot_delta, [0.025, 0.975]).tolist(),
        "mcc": mcc, "mcc_p_one_sided": float(p_mcc),
        "mcc_ci95": np.quantile(boot_mcc, [0.025, 0.975]).tolist(),
        "permutations": permutations, "bootstrap_replicates": bootstrap,
    }


def load_model(model_info, dtype):
    local = Path.home() / "hf_models" / model_info["path"]
    if not (local / "config.json").is_file():
        raise FileNotFoundError(f"missing local model directory: {local}")
    # Phi-4's config points to old remote code that imports symbols removed from recent
    # Transformers. The integrated Phi3 implementation loads it correctly when remote code
    # is disabled. Other candidates use their current repository tokenizer implementation.
    trust_remote = not model_info["repo"].startswith("microsoft/Phi-4-")
    tokenizer = AutoTokenizer.from_pretrained(str(local), local_files_only=True, trust_remote_code=trust_remote)
    tokenizer.padding_side = "left"  # decoder-only batched generation must use left padding
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model_info["loader"] == "conditional":
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            str(local), local_files_only=True, dtype=dtype, trust_remote_code=True,
            attn_implementation="eager",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(local), local_files_only=True, dtype=dtype, trust_remote_code=trust_remote,
            attn_implementation="eager",
        )
    model.to(torch.device("mps"))
    model.eval()
    force_greedy(model)
    return tokenizer, model


@torch.inference_mode()
def run_one(key, info, sentences, labels, batch_size, max_new_tokens, limit,
            permutations, bootstrap):
    device = torch.device("mps")
    dtype = torch.bfloat16
    tokenizer, model = load_model(info, dtype)
    n = min(limit, len(sentences)) if limit else len(sentences)
    sentences, labels = sentences[:n], labels[:n]
    preds, responses = [], []
    start = time.perf_counter()
    for offset in range(0, n, batch_size):
        ss = sentences[offset:offset + batch_size]
        prompts = [build_prompt(tokenizer, s) for s in ss]
        enc = tokenizer(prompts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=tokenizer.eos_token_id)
        prompt_width = enc["input_ids"].shape[1]
        decoded = tokenizer.batch_decode(out[:, prompt_width:], skip_special_tokens=True)
        responses.extend(decoded)
        preds.extend(extract_label(r) for r in decoded)
        if (offset // batch_size) % 25 == 0:
            print(f"  {key}: {min(offset + batch_size, n)}/{n}", flush=True)
    torch.mps.synchronize()
    elapsed = time.perf_counter() - start
    metrics = score_and_test(labels, np.asarray(preds), permutations, bootstrap)
    metrics.update({"model": key, "repo": info["repo"], "elapsed_s": elapsed,
                    "seconds_per_sample": elapsed / n,
                    "mean_response_chars": float(np.mean([len(r) for r in responses])),
                    "responses_preview": responses[:5]})
    del model, tokenizer
    gc.collect()
    torch.mps.empty_cache()
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["all"], choices=["all", *MODELS.keys()])
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--permutations", type=int, default=5000)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    names = list(MODELS) if "all" in args.models else args.models
    sentences, labels = fixed_test_split()
    RESULTS.mkdir(exist_ok=True)
    results = []
    for key in names:
        info = MODELS[key]
        print(f"\n=== {key} / {info['repo']} ===", flush=True)
        try:
            r = run_one(key, info, sentences, labels, args.batch_size, args.max_new_tokens,
                        args.limit, args.permutations, args.bootstrap)
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "responses_preview"}, indent=2))
            (RESULTS / f"humor_{key}.json").write_text(json.dumps(r, indent=2))
        except Exception as e:
            traceback.print_exc()
            results.append({"model": key, "repo": info["repo"], "error": f"{type(e).__name__}: {e}"})
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    out = RESULTS / "humor_summary.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")
    print("\nmodel            n valid   F1      F1 always  ΔF1     p(ΔF1)  MCC     p(MCC)")
    for r in results:
        if "f1" not in r or r["f1"] is None:
            print(f"{r['model']:16} ERROR {r.get('error', '')}")
        else:
            print(f"{r['model']:16} {r['n_valid']:4} {r['valid_rate']:5.1%} {r['f1']:7.3f} "
                  f"{r['f1_always_humorous']:9.3f} {r['f1_delta_vs_always_humorous']:+7.3f} "
                  f"{r['f1_delta_p_one_sided']:8.4g} {r['mcc']:7.3f} {r['mcc_p_one_sided']:9.4g}")


if __name__ == "__main__":
    main()
