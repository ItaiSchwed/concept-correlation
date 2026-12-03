"""Does the humor leak back in through the other tokens? Erase at ALL sentence-dependent prompt positions.

The earlier sweep edited only the last prompt token. Here, at the same layer and in the same prefill-only
way, every other prompt position that can depend on the sentence is erased too:
  * last token      : the same last-token eraser as before (so the two experiments differ only by the extra edits)
  * other positions : one eraser fit on the pooled per-token states of the train sentences, using the
                      sentence's label for every token. The fit uses running sums (no storage of ~250k vectors).
  * shared system-prompt tokens are left alone (identical for every sentence, so they cannot leak).
Control: the same construction with humor-unrelated principal components removed, damage-matched per position type.
Sanity check: at layer 35 the other tokens feed nothing, so the result must equal the last-token-only result.

  venv/bin/python -u adapter_speed/erase_all_positions.py --stage all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_sweep import (LAYERS, RIDGE, SWEEP_DIR, ConditionRunner, SubspaceEraser,  # noqa: E402
                         choose_unrelated_components, load_cache, load_model, matched_damage_control)
from fast_adapter import AllPositionsAdapter  # noqa: E402
from leace_baseline import LinearEraser  # noqa: E402
from train_smollm3 import DEVICE, format_prompt, load_data_rows, seed_all  # noqa: E402

TOKEN_STATS = SWEEP_DIR / "token_moments.pt"
CONTROL_LAYERS = [30, 25, 20]  # layer 35 is skipped: other tokens cannot matter there
MAX_ABS_CORR = 0.18  # a component this correlated with the label is "humor-related" (about AUC 0.6)


def common_prefix_len(tok, sentences, n=200):
    """Number of leading prompt tokens that are identical for every sentence (the shared system prompt)."""
    ids = [tok(format_prompt(tok, s))["input_ids"] for s in sentences[:n]]
    prefix = 0
    while prefix < min(map(len, ids)) and all(i[prefix] == ids[0][prefix] for i in ids):
        prefix += 1
    return prefix


def to_np(t):  # MPS has no float64: accumulate in float64 on the CPU
    return t.cpu().double().numpy()


# --------------------------------------------------------------- extraction
def extract_token_moments(layers=LAYERS, batch_size=16):
    """Running mean / covariance / cross-covariance of per-token states over the train sentences."""
    seed_all()
    model, tok = load_model("right")
    rows = load_data_rows()["train"]
    sentences, labels = rows["sentence"].tolist(), torch.as_tensor(rows["gold"].to_numpy(), dtype=torch.float32)
    prefix_len = common_prefix_len(tok, sentences)
    print(f"shared prompt prefix: {prefix_len} tokens", flush=True)
    captured, handles = {}, []
    for layer in layers:
        def hook(module, args, output, layer=layer):
            captured[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    dim = model.config.hidden_size
    stats = {layer: {"n": 0, "sy": 0.0, "sx": np.zeros(dim), "sxy": np.zeros(dim), "sxx": np.zeros((dim, dim))}
             for layer in layers}
    prompts = [format_prompt(tok, s) for s in sentences]
    for start in range(0, len(prompts), batch_size):
        enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=512).to(DEVICE)
        with torch.inference_mode():
            model(**enc, use_cache=False)
        mask = enc["attention_mask"].bool()
        keep = mask & (torch.arange(mask.shape[1], device=DEVICE) >= prefix_len)  # right padding: index == position
        last = mask.sum(1) - 1
        keep[torch.arange(len(last), device=DEVICE), last] = False  # the last token has its own eraser
        y = labels[start:start + len(last)].to(DEVICE)[:, None].expand_as(keep)[keep]
        for layer in layers:
            x = captured[layer][keep].float()
            s = stats[layer]
            s["n"] += len(x)
            s["sy"] += float(y.sum())
            s["sx"] += to_np(x.sum(0))
            s["sxy"] += to_np((x * y[:, None]).sum(0))
            s["sxx"] += to_np(x.T @ x)
        if start % 1024 == 0:
            print(f"token moments: {start}/{len(prompts)}", flush=True)
    for h in handles:
        h.remove()
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"prefix_len": prefix_len, "stats": stats}, TOKEN_STATS)
    print("saved", TOKEN_STATS)


# ------------------------------------------------------------------ erasers
def token_moments(s):
    n = s["n"]
    mu, ybar = s["sx"] / n, s["sy"] / n
    return mu, s["sxx"] / n - np.outer(mu, mu), s["sxy"] / n - mu * ybar, ybar


def removed_variance_share(eraser, cov):
    M = eraser.affine()[0].astype(np.float64) - np.eye(len(cov))
    return float(np.trace(M @ cov @ M.T) / np.trace(cov))


def token_erasers(stats, ridge=RIDGE):
    """(real eraser, damage-matched control, info) for one kind of position, fit from its moments."""
    mu, cov, cross, ybar = token_moments(stats)
    real = LinearEraser.from_moments(mu, cov, cross, ridge)
    ridge_cov = cov + ridge * np.trace(cov) / len(cov) * np.eye(len(cov))
    target = removed_variance_share(real, cov)
    vals, vecs = np.linalg.eigh(cov)
    vals, vecs = vals[::-1], vecs[:, ::-1]
    y_sd = np.sqrt(ybar * (1 - ybar))

    def score_of(i):
        corr = float(vecs[:, i] @ cross / (np.sqrt(max(vals[i], 1e-12)) * y_sd))
        return corr, abs(corr) >= MAX_ABS_CORR
    chosen, skipped, share = choose_unrelated_components(vals, vecs, score_of, target, len(vals),
                                                         never_overshoot=True)
    info = {"n_token_vectors": int(stats["n"]), "token_level_r2_of_funniness_number": float(cross @ np.linalg.solve(ridge_cov, cross) / (ybar * (1 - ybar))),
            "target_variance_share": target, "control_achieved_variance_share": share,
            "control_n_components": len(chosen), "control_skipped_related_pcs": skipped[:5]}
    return real, SubspaceEraser(vecs[:, chosen], mu), info


# ------------------------------------------------------------------ model
def all_positions_stage(layers, max_samples=None):
    x_all, y = load_cache()
    saved = torch.load(TOKEN_STATS, weights_only=False)
    rows = load_data_rows()["test"]
    sentences, labels = rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int)
    if max_samples:
        sentences, labels = sentences[:max_samples], labels[:max_samples]
    runner = ConditionRunner(sentences, labels, "_smoke" if max_samples else "")
    runner.record("raw")
    for layer in layers:
        last_real = LinearEraser(x_all[layer]["train"], y["train"], RIDGE)
        other_real, other_control, info = token_erasers(saved["stats"][layer])
        runner.results[f"L{layer}_all_positions_fit_info"] = info
        make = lambda last, other: AllPositionsAdapter([last.affine()], other.affine(), saved["prefix_len"])
        runner.record(f"L{layer}_erase_humor_all_positions", make(last_real, other_real), layer)
        if layer in CONTROL_LAYERS:
            last_control, _ = matched_damage_control(x_all[layer]["train"], y["train"], last_real)
            runner.record(f"L{layer}_control_matched_damage_all_positions", make(last_control, other_control), layer)
    runner.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "model", "all"], default="all")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--max-samples", type=int, default=None, help="smoke test only")
    args = ap.parse_args()
    if args.stage in ("extract", "all") and not TOKEN_STATS.exists():
        extract_token_moments()
    if args.stage in ("model", "all"):
        all_positions_stage(args.layers or sorted(LAYERS, reverse=True), args.max_samples)


if __name__ == "__main__":
    main()
