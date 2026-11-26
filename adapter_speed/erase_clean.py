"""Clean redo of the layer sweep.

What is different from the first sweep (see FINDINGS.md Findings 9 to 11):
  * float32 model and TRUE greedy decoding (the first sweep sampled at temperature 0.6, in bf16)
  * erasers are fit in float32 on the same forward path (left padding) they are applied on
  * one eraser per template position (the 12 shared tokens after the sentence, offset 1 = the last token)
    plus one for the sentence tokens, instead of one pooled eraser that missed the template tokens
  * a GATE before any generation: inside the model, a fresh linear probe must be at chance at every position
Conditions per layer: last token only vs all positions, each with the humor eraser and a damage-matched control.

  venv/bin/python -u adapter_speed/erase_clean.py --stage all        (add --smoke for a quick test)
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
from erase_all_positions import to_np, token_erasers  # noqa: E402
from erase_recovery import add_capture_hooks, forward, load_sentences  # noqa: E402
from erase_sweep import SWEEP_DIR, ConditionRunner, load_model  # noqa: E402
from eval_ae_isolation import fit_probe, score  # noqa: E402
from fast_adapter import AllPositionsAdapter, FusedAdapter  # noqa: E402
from train_smollm3 import format_prompt, load_data_rows, seed_all  # noqa: E402

FP32 = torch.float32
LAYERS = [35, 30, 25, 20, 15, 10, 5]
CONTROL_LAST_ONLY = [35, 30, 25, 20, 15, 10]
CONTROL_ALL_POSITIONS = [30, 25, 20, 15, 10]
BATCH = 16
GATE_TRAIN, GATE_MAX_DEVIATION, BODY_SAMPLE = 2000, 0.07, 6
RESULTS = HERE / "results"
GATE_OUT = RESULTS / "erase_clean_gate.json"
MODEL_OUT = RESULTS / "erase_clean_model.json"
RESPONSES_OUT = RESULTS / "erase_clean_responses.json"


def erasers_path(smoke):
    return SWEEP_DIR / ("clean_erasers_smoke.pt" if smoke else "clean_erasers.pt")


def prompt_edges(tok, sentences, n=400):
    """(shared prefix length, shared suffix length) in tokens across prompts."""
    ids = [tok(format_prompt(tok, s))["input_ids"] for s in sentences[:n]]
    prefix = suffix = 0
    while all(i[prefix] == ids[0][prefix] for i in ids):
        prefix += 1
    while all(i[-1 - suffix] == ids[0][-1 - suffix] for i in ids):
        suffix += 1
    return prefix, suffix


def stats_from_arrays(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    return {"n": len(x), "sy": float(y.sum()), "sx": x.sum(0), "sxy": x.T @ y, "sxx": x.T @ x}


# ----------------------------------------------------------------- extract
def extract(layers, n_sentences, smoke):
    seed_all()
    model, tok = load_model("left", FP32)
    rows = load_data_rows()["train"].iloc[:n_sentences]
    sentences, labels = rows["sentence"].tolist(), rows["gold"].to_numpy().astype(np.float32)
    prefix_len, suffix_len = prompt_edges(tok, sentences)
    print(f"shared prefix {prefix_len} tokens, shared suffix {suffix_len} tokens", flush=True)
    captured = {}
    handles = add_capture_hooks(model, layers, captured)
    dim = model.config.hidden_size
    suffix_raw = {l: [[] for _ in range(suffix_len)] for l in layers}
    body = {l: {"n": 0, "sy": 0.0, "sx": np.zeros(dim), "sxy": np.zeros(dim), "sxx": np.zeros((dim, dim))}
            for l in layers}
    for start in range(0, len(sentences), BATCH):
        mask = forward(model, tok, sentences, start)
        y = torch.as_tensor(labels[start:start + len(mask)], device=mask.device)
        sel = mask.bool() & ((mask.cumsum(1) - 1) >= prefix_len)
        sel[:, -suffix_len:] = False  # template tokens get their own erasers
        y_tok = y[:, None].expand_as(sel)[sel]
        for l in layers:
            hs = captured[l]
            for k in range(1, suffix_len + 1):
                suffix_raw[l][k - 1].append(hs[:, -k].cpu().numpy())
            x, s = hs[sel], body[l]
            s["n"] += len(x)
            s["sy"] += float(y_tok.sum())
            s["sx"] += to_np(x.sum(0))
            s["sxy"] += to_np((x * y_tok[:, None]).sum(0))
            s["sxx"] += to_np(x.T @ x)
        if start % 1024 == 0:
            print(f"extract: {start}/{len(sentences)}", flush=True)
    for h in handles:
        h.remove()
    del model
    out = {"prefix_len": prefix_len, "suffix_len": suffix_len, "layers": {}}
    for l in layers:
        classes = {f"suffix_{k}": stats_from_arrays(np.concatenate(suffix_raw[l][k - 1]), labels)
                   for k in range(1, suffix_len + 1)}
        classes["body"] = body[l]
        out["layers"][l] = {}
        for name, st in classes.items():
            real, control, info = token_erasers(st)
            out["layers"][l][name] = {"real": real.affine(), "control": control.affine(), "info": info}
        shares = {n: round(v["info"]["target_variance_share"], 3) for n, v in out["layers"][l].items()}
        print(f"layer {l} fitted; variance share removed per position: {shares}", flush=True)
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(out, erasers_path(smoke))
    print("saved", erasers_path(smoke))


def load_erasers(smoke):
    return torch.load(erasers_path(smoke), weights_only=False)


def last_only_adapter(maps, layer, kind):
    return FusedAdapter.from_affine(*maps["layers"][layer]["suffix_1"][kind])


def all_positions_adapter(maps, layer, kind):
    by_name = maps["layers"][layer]
    tails = [by_name[f"suffix_{k}"][kind] for k in range(1, maps["suffix_len"] + 1)]
    return AllPositionsAdapter(tails, by_name["body"][kind], maps["prefix_len"])


# -------------------------------------------------------------------- gate
def collect_states(model, tok, splits, layers, adapter, suffix_len, prefix_len, rng):
    """Probe inputs per position kind, captured AFTER the adapter (so they are the edited states)."""
    classes = [f"suffix_{k}" for k in range(1, suffix_len + 1)] + ["body", "body_mean"]
    captured = {}
    handles = add_capture_hooks(model, layers, captured)  # registered after the adapter's hook
    data = {l: {s: {c: [] for c in classes} for s in splits} for l in layers}
    labels = {s: {c: [] for c in classes} for s in splits}
    for split, (sents, ys) in splits.items():
        for start in range(0, len(sents), BATCH):
            mask = forward(model, tok, sents, start, adapter)
            real_index, valid = (mask.cumsum(1) - 1).cpu().numpy(), mask.bool().cpu().numpy()
            hs = {l: captured[l].float().cpu().numpy() for l in layers}
            for b in range(len(valid)):
                y = int(ys[start + b])
                cols = np.where(valid[b] & (real_index[b] >= prefix_len))[0]
                cols = cols[cols < valid.shape[1] - suffix_len]
                pick = rng.choice(cols, size=min(BODY_SAMPLE, len(cols)), replace=False)
                for c in classes:
                    labels[split][c] += [y] * (len(pick) if c == "body" else 1)
                for l in layers:
                    for k in range(1, suffix_len + 1):
                        data[l][split][f"suffix_{k}"].append(hs[l][b, -k][None])
                    data[l][split]["body"].append(hs[l][b, pick])
                    data[l][split]["body_mean"].append(hs[l][b, cols].mean(0, keepdims=True))
    for h in handles:
        h.remove()
    return classes, data, labels


def probe_aucs(classes, data_l, labels):
    out = {}
    for c in classes:
        xtr, xte = (np.concatenate(data_l[s][c]) for s in ("train", "test"))
        out[c] = score(fit_probe(xtr, np.array(labels["train"][c])), xte, np.array(labels["test"][c]))[0]
    return out


def gate(layers, n_train, n_test, smoke):
    seed_all()
    maps = load_erasers(smoke)
    model, tok = load_model("left", FP32)
    (tr_s, tr_y), (te_s, te_y) = load_sentences(n_train, n_test)
    splits = {"train": (tr_s, tr_y), "test": (te_s, te_y)}
    S, P = maps["suffix_len"], maps["prefix_len"]
    rng = np.random.default_rng(0)
    raw_layers = [l for l in layers if l == 20] or layers[:1]  # one unedited reference layer is enough
    classes, data, labels = collect_states(model, tok, splits, raw_layers, None, S, P, rng)
    raw = {l: probe_aucs(classes, data[l], labels) for l in raw_layers}
    results = {}
    for l in layers:
        adapter = all_positions_adapter(maps, l, "real").install(model, only_prefill=True, layer=l)
        _, d, lab = collect_states(model, tok, splits, [l], adapter, S, P, rng)
        adapter.remove()
        edited = probe_aucs(classes, d[l], lab)
        worst = max(edited, key=lambda c: abs(edited[c] - 0.5))
        results[l] = {"raw_auc": raw.get(l), "edited_auc": edited, "worst_class": worst,
                      "max_deviation_from_chance": abs(edited[worst] - 0.5),
                      "pass": abs(edited[worst] - 0.5) <= GATE_MAX_DEVIATION}
        print(f"gate layer {l}: worst {worst} AUC {edited[worst]:.3f}, pass={results[l]['pass']}", flush=True)
    path = GATE_OUT.with_name(GATE_OUT.stem + ("_smoke" if smoke else "") + ".json")
    path.write_text(json.dumps(results, indent=2))


# ------------------------------------------------------------------- model
def model_stage(layers, max_samples, smoke):
    maps = load_erasers(smoke)
    rows = load_data_rows()["test"]
    sentences, labels = rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int)
    if max_samples:
        sentences, labels = sentences[:max_samples], labels[:max_samples]
    runner = ConditionRunner(sentences, labels, "_smoke" if smoke else "", MODEL_OUT, RESPONSES_OUT, FP32)
    record = runner.record
    record("raw")
    for l in layers:
        record(f"L{l}_last_only_erase", last_only_adapter(maps, l, "real"), l)
        if l in CONTROL_LAST_ONLY:
            record(f"L{l}_last_only_control", last_only_adapter(maps, l, "control"), l)
        if l != 35:  # at the last layer the other positions feed nothing
            record(f"L{l}_all_positions_erase", all_positions_adapter(maps, l, "real"), l)
            if l in CONTROL_ALL_POSITIONS:
                record(f"L{l}_all_positions_control", all_positions_adapter(maps, l, "control"), l)
    runner.save()


# ------------------------------------------------------------------ report
def report():
    print("\nGATE (inside the model, fresh linear probe AUC after the all-positions edit; 0.5 = chance)")
    if GATE_OUT.exists():
        gate_rows = json.loads(GATE_OUT.read_text())
        print("| Layer | AUC last token | worst template position | AUC body tokens | AUC body mean | max |AUC-0.5| | pass |")
        print("|---|---|---|---|---|---|---|")
        for l, r in gate_rows.items():
            e = r["edited_auc"]
            tails = {c: v for c, v in e.items() if c.startswith("suffix_")}
            w = max(tails, key=lambda c: abs(tails[c] - 0.5))
            print(f"| {l} | {e['suffix_1']:.3f} | {w} {tails[w]:.3f} | {e['body']:.3f} | {e['body_mean']:.3f} "
                  f"| {r['max_deviation_from_chance']:.3f} | {r['pass']} |")
    if MODEL_OUT.exists():
        m = json.loads(MODEL_OUT.read_text())
        raw = m["raw"]

        def cell(key):
            v = m.get(key)
            return ("not run", "not run") if v is None else (f"{v['valid_rate']:.1%}", f"{v['invalid_as_not_mcc']:.2f}")
        print(f"\nMODEL LEVEL (float32, greedy). Raw model: valid {raw['valid_rate']:.1%}, "
              f"says Humorous {raw['says_humorous']:.0%}, MCC {raw['invalid_as_not_mcc']:.2f}")
        print("| Edit at layer | Valid, last token | MCC humor erased, last token | MCC same-size unrelated edit, last token "
              "| Valid, all positions | MCC humor erased, all positions | MCC same-size unrelated edit, all positions |")
        print("|---|---|---|---|---|---|---|")
        for l in sorted(LAYERS, reverse=True):
            v_last, m_last = cell(f"L{l}_last_only_erase")
            _, c_last = cell(f"L{l}_last_only_control")
            v_all, m_all = cell(f"L{l}_all_positions_erase")
            _, c_all = cell(f"L{l}_all_positions_control")
            print(f"| {l} | {v_last} | {m_last} | {c_last} | {v_all} | {m_all} | {c_all} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "gate", "model", "report", "all"], default="all")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    layers = args.layers or LAYERS
    n_extract, (g_train, g_test), max_samples = ((96, (60, 40), 24) if args.smoke
                                                   else (7000, (GATE_TRAIN, None), None))
    if args.stage in ("extract", "all") and not erasers_path(args.smoke).exists():
        extract(layers, n_extract, args.smoke)
    if args.stage in ("gate", "all"):
        gate(layers, g_train, g_test, args.smoke)
    if args.stage in ("model", "all"):
        model_stage(sorted(layers, reverse=True), max_samples, args.smoke)
    report()


if __name__ == "__main__":
    main()
