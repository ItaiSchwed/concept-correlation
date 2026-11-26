"""Where does a closed-form linear eraser stop working? Layer sweep, probes AND full-model generation.

Stages (each resumable; run from repo root):
  extract : last-prompt-token states at several layers for the train and test sentences
  probes  : per layer, can fresh probes (straight-line / small neural net) still read humor after erasing?
  model   : per layer, put the eraser inside SmolLM3 and let it answer. For each condition we report
            the valid-response rate and the answer mix, so "the model talks nonsense" cannot pass as
            "the model forgot humor". Controls: raw model, and an eraser fit on SHUFFLED labels.

  venv/bin/python -u adapter_speed/erase_sweep.py --stage all
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import force_greedy  # noqa: E402
from eval_ae_isolation import fit_probe, score  # noqa: E402
from fast_adapter import FusedAdapter  # noqa: E402
from leace_baseline import LinearEraser, evaluate  # noqa: E402
from train_smollm3 import (DEVICE, DTYPE, MODEL_PATH, format_prompt, load_data_rows,  # noqa: E402
                           parse_label, seed_all)

LAYERS = [5, 10, 15, 20, 25, 30, 33, 35]
LAST_LAYER = 35
RIDGE = 1e-2
SWEEP_DIR = HERE / "artifacts" / "smollm3_layer_sweep"
CACHE = SWEEP_DIR / "hidden_layers.pt"
PROBES_OUT = HERE / "results" / "erase_sweep_probes.json"
MODEL_OUT = HERE / "results" / "erase_sweep_model.json"
RESPONSES_OUT = HERE / "results" / "erase_sweep_responses.json"


def load_model(padding_side, dtype=DTYPE):
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    tok.padding_side = padding_side
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH), local_files_only=True, dtype=dtype, attn_implementation="eager").to(DEVICE).eval()
    return force_greedy(model), tok


# ---------------------------------------------------------------- extract
def extract(layers=LAYERS, batch_size=16):
    seed_all()
    model, tok = load_model("right")
    captured, handles = {}, []
    for layer in layers:
        def hook(module, args, output, layer=layer):
            captured[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        handles.append(model.model.layers[layer].register_forward_hook(hook))
    rows, cache = load_data_rows(), {"labels": {}}
    for split in ("train", "test"):
        prompts = [format_prompt(tok, s) for s in rows[split]["sentence"]]
        chunks = {layer: [] for layer in layers}
        for start in range(0, len(prompts), batch_size):
            enc = tok(prompts[start:start + batch_size], return_tensors="pt", padding=True,
                      truncation=True, max_length=512).to(DEVICE)
            with torch.inference_mode():
                model(**enc, use_cache=False)
            last = enc["attention_mask"].sum(1).long() - 1
            idx = torch.arange(len(last), device=last.device)
            for layer in layers:
                chunks[layer].append(captured[layer][idx, last].cpu().to(torch.bfloat16))
            if start % 1024 == 0:
                print(f"extract {split}: {start}/{len(prompts)}", flush=True)
        for layer in layers:
            cache.setdefault(layer, {})[split] = torch.cat(chunks[layer])
        cache["labels"][split] = torch.as_tensor(rows[split]["gold"].to_numpy(), dtype=torch.long)
    for h in handles:
        h.remove()
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(cache, CACHE)
    print("saved", CACHE)


def load_cache():
    cache = torch.load(CACHE)
    y = {k: v.numpy() for k, v in cache["labels"].items()}
    x = {layer: {s: v.float().numpy() for s, v in cache[layer].items()} for layer in cache if layer != "labels"}
    return x, y


# ----------------------------------------------------------------- probes
def probes_stage():
    x_all, y = load_cache()
    rows = []
    for layer in sorted(x_all):
        x = x_all[layer]
        eraser = LinearEraser(x["train"], y["train"], RIDGE)
        A, b = eraser.affine()
        assert np.allclose(x["test"] @ A.T + b, eraser.erase(x["test"]), atol=1e-2), "affine != erase"
        raw_auc, raw_mcc = score(fit_probe(x["train"], y["train"]), x["test"], y["test"])
        row = {"layer": layer, "raw_linear_auc": raw_auc, "raw_linear_mcc": raw_mcc,
               "relative_mse": float(np.mean((eraser.erase(x["test"]) - x["test"]) ** 2) / x["test"].var(0).mean()),
               **evaluate(x, y, RIDGE)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    PROBES_OUT.write_text(json.dumps(rows, indent=2))
    print(f"{'layer':>5} {'rawAUC':>7} {'linAUC':>7} {'linMCC':>7} {'mlpAUC':>7} {'mlpMCC':>7} {'mse':>7}")
    for r in rows:
        print(f"{r['layer']:5d} {r['raw_linear_auc']:7.3f} {r['fresh_linear_auc']:7.3f} {r['fresh_linear_mcc']:7.3f} "
              f"{r['fresh_mlp_auc']:7.3f} {r['fresh_mlp_mcc']:7.3f} {r['mse_neutral']:7.4f}")


# ------------------------------------------------------------------ model
MATCHED_LAYERS = [35, 33, 30, 25, 20]  # where erasing humor changes the answers


class SubspaceEraser:
    """Remove several fixed orthonormal directions (columns of V) by plain orthogonal projection."""

    def __init__(self, directions, mu):
        self.V, self.mu = directions, mu

    def affine(self):
        A = np.eye(len(self.mu)) - self.V @ self.V.T
        return A.astype(np.float32), (self.V @ (self.V.T @ self.mu)).astype(np.float32)


def choose_unrelated_components(vals, vecs, score_of, target, max_components=400, never_overshoot=False):
    """Walk principal components from largest to smallest, skipping humor-related ones, until the
    removed variance share reaches `target`. score_of(i) -> (humor-relatedness score, is_related).
    never_overshoot: also skip components that would push the total past the target (for tiny targets)."""
    total, chosen, skipped, share = vals.sum(), [], [], 0.0
    for i in range(max_components):
        if share >= target * (0.98 if never_overshoot else 1.0):
            break
        if never_overshoot and share + vals[i] / total > target:
            continue
        score, related = score_of(i)
        if related:
            skipped.append({"pc": i, "score": score, "variance_share": float(vals[i] / total)})
        else:
            chosen.append(i)
            share += float(vals[i] / total)
    return chosen, skipped, share


def matched_damage_control(x_train, y_train, real, max_components=400, max_humor_auc_gap=0.1):
    """Remove the largest principal components that do NOT predict humor (train labels only), until
    the removed variance matches what the real eraser removes. Same damage, unrelated direction(s)."""
    mu = x_train.mean(0)
    vals, vecs = np.linalg.eigh(np.cov((x_train - mu).T))
    vals, vecs = vals[::-1], vecs[:, ::-1]
    target = float(np.mean(np.sum((real.erase(x_train) - x_train) ** 2, axis=1)) / vals.sum())

    def score_of(i):
        auc = float(roc_auc_score(y_train, (x_train - mu) @ vecs[:, i]))
        return auc, abs(auc - 0.5) >= max_humor_auc_gap
    chosen, skipped, share = choose_unrelated_components(vals, vecs, score_of, target, max_components)
    info = {"target_variance_share": target, "achieved_variance_share": share,
            "n_components_removed": len(chosen), "skipped_humor_related_pcs": skipped}
    return SubspaceEraser(vecs[:, chosen], mu), info


def affine_adapter(eraser):
    return FusedAdapter.from_affine(*eraser.affine())


def run_condition(model, tok, sentences, adapter=None, layer=LAST_LAYER, only_prefill=True,
                  batch_size=2, max_new_tokens=12):
    if adapter is not None:
        adapter.install(model, only_prefill=only_prefill, layer=layer)
    responses, lengths = [], []
    t0 = time.perf_counter()
    try:
        for start in range(0, len(sentences), batch_size):
            prompts = [format_prompt(tok, s) for s in sentences[start:start + batch_size]]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
            if adapter is not None:
                adapter.prepare(enc["attention_mask"])
            with torch.inference_mode():
                out = model.generate(**enc, generation_config=GenerationConfig(
                    max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id))
            gen = out[:, enc["input_ids"].shape[1]:]
            responses.extend(tok.batch_decode(gen, skip_special_tokens=True))
            for row in gen:
                stop = (row == tok.eos_token_id).nonzero()
                lengths.append(int(stop[0].item()) + 1 if len(stop) else len(row))
    finally:
        if adapter is not None:
            adapter.remove()
    return responses, lengths, time.perf_counter() - t0


def summarize(responses, lengths, seconds, labels, raw_preds=None):
    preds = np.array([parse_label(r) for r in responses])
    valid = preds >= 0
    as_not = np.where(valid, preds, 0)
    out = {"valid_rate": float(valid.mean()),
           "says_humorous": float((preds == 1).mean()), "says_not": float((preds == 0).mean()),
           "invalid": float((~valid).mean()),
           "valid_mcc": float(matthews_corrcoef(labels[valid], preds[valid])) if valid.any() else None,
           "valid_f1": float(f1_score(labels[valid], preds[valid], zero_division=0)) if valid.any() else None,
           "invalid_as_not_mcc": float(matthews_corrcoef(labels, as_not)),
           "invalid_as_not_f1": float(f1_score(labels, as_not, zero_division=0)),
           "mean_new_tokens": float(np.mean(lengths)), "seconds": seconds}
    if raw_preds is not None:
        both = valid & (raw_preds >= 0)
        out["flip_rate_vs_raw"] = float((preds[both] != raw_preds[both]).mean()) if both.any() else None
    return out, preds


def head_alignment(model, tok, eraser):
    """cosines between the eraser's directions and the output head's own Humorous-vs-Not direction."""
    hum, not_ = (tok.encode(w, add_special_tokens=False)[0] for w in ("Humorous", "Not"))
    head = model.lm_head.weight.detach().float().cpu()
    readout = (model.model.norm.weight.detach().float().cpu() * (head[hum] - head[not_])).numpy().astype(np.float64)
    read, removed = eraser.read_vector(), eraser.sqrt @ eraser.unit

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {"cos_read_vs_head": cos(read, readout), "cos_removed_vs_head": cos(removed, readout)}


class ConditionRunner:
    """Runs the model under one condition at a time and keeps a resumable results file."""

    def __init__(self, sentences, labels, suffix="", model_out=MODEL_OUT, responses_out=RESPONSES_OUT,
                 dtype=DTYPE):  # suffix: smoke runs must not pollute results
        self.sentences, self.labels = sentences, labels
        self.model_out = model_out.with_name(model_out.stem + suffix + ".json")
        self.responses_out = responses_out.with_name(responses_out.stem + suffix + ".json")
        self.results = json.loads(self.model_out.read_text()) if self.model_out.exists() else {}
        self.responses = json.loads(self.responses_out.read_text()) if self.responses_out.exists() else {}
        self.model, self.tok = load_model("left", dtype)

    def save(self):
        self.model_out.write_text(json.dumps(self.results, indent=2))
        self.responses_out.write_text(json.dumps(self.responses))

    def record(self, key, adapter=None, layer=LAST_LAYER, only_prefill=True):
        if key in self.results:
            return
        resp, lens, secs = run_condition(self.model, self.tok, self.sentences, adapter, layer, only_prefill)
        raw_preds = (np.array([parse_label(r) for r in self.responses["raw"]])
                     if "raw" in self.responses else None)
        summary, _ = summarize(resp, lens, secs, self.labels, raw_preds)
        self.results[key], self.responses[key] = summary, resp
        self.save()
        print(key, json.dumps(summary), flush=True)


def model_stage(layers, max_samples=None):
    x_all, y = load_cache()
    rows = load_data_rows()["test"]
    sentences, labels = rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int)
    if max_samples:
        sentences, labels = sentences[:max_samples], labels[:max_samples]
    runner = ConditionRunner(sentences, labels, "_smoke" if max_samples else "")
    results, model, tok, record = runner.results, runner.model, runner.tok, runner.record
    rng = np.random.default_rng(0)

    record("raw")
    for layer in layers:
        x = x_all[layer]
        real = LinearEraser(x["train"], y["train"], RIDGE)
        control = LinearEraser(x["train"], rng.permutation(y["train"]), RIDGE)
        if layer == LAST_LAYER:
            results[f"L{layer}_head_alignment"] = head_alignment(model, tok, real)
        record(f"L{layer}_erase_humor", affine_adapter(real), layer)
        record(f"L{layer}_control_shuffled_labels", affine_adapter(control), layer)
        if layer in MATCHED_LAYERS:
            matched, info = matched_damage_control(x["train"], y["train"], real)
            results[f"L{layer}_matched_control_info"] = info
            record(f"L{layer}_control_matched_damage_pc", affine_adapter(matched), layer)
        if layer == LAST_LAYER:
            record(f"L{layer}_erase_humor_all_steps", affine_adapter(real), layer, only_prefill=False)
    runner.save()


def report():
    """Markdown table: the last-token edit and the all-positions edit side by side."""
    model = json.loads(MODEL_OUT.read_text())
    raw = model["raw"]

    def cell(key):
        m = model.get(key)
        return ("not run", "not run") if m is None else (f"{m['valid_rate']:.1%}", f"{m['invalid_as_not_mcc']:.2f}")

    print("| Edit at layer | Valid, last token | MCC humor erased, last token | MCC same-size unrelated edit, last token "
          "| Valid, all positions | MCC humor erased, all positions | MCC same-size unrelated edit, all positions |")
    print("|---|---|---|---|---|---|---|")
    print(f"| no edit | {raw['valid_rate']:.1%} | {raw['invalid_as_not_mcc']:.2f} | n/a | same | same | n/a |")
    for layer in sorted(LAYERS, reverse=True):
        valid_last, mcc_last = cell(f"L{layer}_erase_humor")
        _, ctrl_last = cell(f"L{layer}_control_matched_damage_pc")
        valid_all, mcc_all = cell(f"L{layer}_erase_humor_all_positions")
        _, ctrl_all = cell(f"L{layer}_control_matched_damage_all_positions")
        print(f"| {layer} | {valid_last} | {mcc_last} | {ctrl_last} | {valid_all} | {mcc_all} | {ctrl_all} |")
    for key in sorted(k for k in model if k.endswith(("all_steps", "alignment", "control_info", "fit_info"))):
        print(key, json.dumps(model[key]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "probes", "model", "report", "all"], default="all")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--max-samples", type=int, default=None, help="smoke test only")
    args = ap.parse_args()
    if args.stage == "report":
        report()
    if args.stage in ("extract", "all") and not CACHE.exists():
        extract()
    if args.stage in ("probes", "all"):
        probes_stage()
    if args.stage in ("model", "all"):
        model_stage(args.layers or sorted(LAYERS, reverse=True), args.max_samples)


if __name__ == "__main__":
    main()
