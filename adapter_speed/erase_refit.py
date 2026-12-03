"""Step 1 of TASKS.md: why does the gate leak, and can a better fit fix it? (tasks 1.3 to 1.5)

Hypothesis: the erasers are exact on the sentences they were fit on but leak on new sentences, because 7,000
sentences against 2,048 dimensions is a small sample. Everything here is offline on float32 states (left and right
padding agree to 4e-6 in float32, Finding 11), so one extraction pass serves every fit and every probe.

  stage extract : float32 states for train, eval and test sentences (template positions + sampled sentence tokens)
  stage diagnose: fit on train; fresh-probe AUC on sentences the eraser was fit on vs held-out eval sentences
  stage select  : sweep the ridge (relative shrinkage of the covariance), choose on eval, never on test
  stage final   : refit on train+eval with the chosen ridge, gate on test, save erasers v2 (same format as v1)
  stage model   : rerun the erase rows of the model sweep with v2 erasers (prefix v2_)

  venv/bin/python -u adapter_speed/erase_refit.py --stage all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_all_positions import to_np, token_erasers, token_moments  # noqa: E402
from erase_clean import (FP32, LAYERS, all_positions_adapter, last_only_adapter,  # noqa: E402
                         prompt_edges, stats_from_arrays)
from erase_recovery import add_capture_hooks, forward  # noqa: E402
from erase_sweep import SWEEP_DIR, ConditionRunner, load_model  # noqa: E402
from leace_baseline import LinearEraser  # noqa: E402
from train_smollm3 import load_data_rows, seed_all  # noqa: E402

SPLITS = ("train", "eval", "test")
RIDGES = [1e-2, 1e-1, 1.0, 10.0]
SELECT_LAYERS = [20, 10]
BATCH, BODY_SAMPLE, PROBE_LAMBDA, MAX_DEVIATION = 16, 6, 300.0, 0.07
REFIT_DIR = SWEEP_DIR / "refit"
RESULTS = HERE / "results"
OUT = RESULTS / "erase_refit.json"
ERASERS_V2 = SWEEP_DIR / "clean_erasers_v2.pt"


# ----------------------------------------------------------------- extract
def empty_stats(dim):
    return {"n": 0, "sy": 0.0, "sx": np.zeros(dim), "sxy": np.zeros(dim), "sxx": np.zeros((dim, dim))}


def extract(layers, limit=None):
    seed_all()
    model, tok = load_model("left", FP32)
    rows = load_data_rows()
    data_in = {s: (rows[s]["sentence"].tolist()[:limit], rows[s]["gold"].to_numpy().astype(np.float32)[:limit])
               for s in SPLITS}
    prefix_len, S = prompt_edges(tok, data_in["train"][0])
    captured = {}
    handles = add_capture_hooks(model, layers, captured)
    dim, rng = model.config.hidden_size, np.random.default_rng(0)
    out = {l: {"suffix": {s: [] for s in SPLITS}, "tokens": {s: [] for s in SPLITS},
               "token_y": {s: [] for s in SPLITS}, "token_starts": {s: [] for s in SPLITS},
               "body_stats": {s: empty_stats(dim) for s in ("train", "eval")}} for l in layers}
    for split in SPLITS:
        sents, ys = data_in[split]
        offset = 0  # running count of sampled tokens, to mark where each sentence's tokens start
        for start in range(0, len(sents), BATCH):
            mask = forward(model, tok, sents, start)
            y = torch.as_tensor(ys[start:start + len(mask)], device=mask.device)
            sel = mask.bool() & ((mask.cumsum(1) - 1) >= prefix_len)
            sel[:, -S:] = False
            picks = []
            for b in range(len(sel)):
                cols = torch.nonzero(sel[b]).squeeze(1).cpu().numpy()
                picks.append(np.sort(rng.choice(cols, size=min(BODY_SAMPLE, len(cols)), replace=False)))
            starts = np.cumsum([0] + [len(p) for p in picks[:-1]]) + offset
            offset += sum(len(p) for p in picks)
            yb = np.concatenate([[ys[start + b]] * len(p) for b, p in enumerate(picks)])
            for l in layers:
                hs, o = captured[l], out[l]
                o["suffix"][split].append(torch.flip(hs[:, -S:], dims=[1]).cpu().numpy())  # index k-1 = offset k
                o["tokens"][split].append(np.concatenate([hs[b, p].cpu().numpy() for b, p in enumerate(picks)]))
                o["token_y"][split].append(yb)
                o["token_starts"][split].append(starts)
                if split in o["body_stats"]:
                    x, yt = hs[sel], y[:, None].expand_as(sel)[sel]
                    s = o["body_stats"][split]
                    s["n"] += len(x)
                    s["sy"] += float(yt.sum())
                    s["sx"] += to_np(x.sum(0))
                    s["sxy"] += to_np((x * yt[:, None]).sum(0))
                    s["sxx"] += to_np(x.T @ x)
            if start % 1024 == 0:
                print(f"extract {split}: {start}/{len(sents)}", flush=True)
    for h in handles:
        h.remove()
    del model
    REFIT_DIR.mkdir(parents=True, exist_ok=True)
    for l in layers:
        o = out[l]
        pack = {"prefix_len": prefix_len, "suffix_len": S, "body_stats": o["body_stats"],
                "y": {s: data_in[s][1] for s in SPLITS}}
        for key in ("suffix", "tokens", "token_y", "token_starts"):
            pack[key] = {s: np.concatenate(o[key][s]) for s in SPLITS}
        torch.save(pack, REFIT_DIR / f"L{l}.pt")
        print("saved layer", l, flush=True)


def load_layer(layer):
    return torch.load(REFIT_DIR / f"L{layer}.pt", weights_only=False)


# ------------------------------------------------------------------ probes
def linear_auc(x_tr, y_tr, x_te, y_te):
    """Ridge-regression readout on standardized features (a linear probe that costs seconds, not minutes)."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    a, b = ((x_tr - mu) / sd).astype(np.float64), ((x_te - mu) / sd).astype(np.float64)
    yc = y_tr - y_tr.mean()
    if len(a) > a.shape[1]:
        w = np.linalg.solve(a.T @ a + PROBE_LAMBDA * np.eye(a.shape[1]), a.T @ yc)
    else:
        w = a.T @ np.linalg.solve(a @ a.T + PROBE_LAMBDA * np.eye(len(a)), yc)
    return float(roc_auc_score(y_te, b @ w))


def cv_auc(x, y):
    """Two-fold probe AUC inside one set of sentences (rows are grouped by sentence, so halves are disjoint)."""
    h = len(x) // 2
    return 0.5 * (linear_auc(x[:h], y[:h], x[h:], y[h:]) + linear_auc(x[h:], y[h:], x[:h], y[:h]))


def views(data, split, erasers=None):
    """Probe inputs per position kind, optionally after the erasers."""
    S, edit = data["suffix_len"], (lambda name, x: x if erasers is None else erasers[name].erase(x))
    out = {f"suffix_{k}": (edit(f"suffix_{k}", data["suffix"][split][:, k - 1]), data["y"][split])
           for k in range(1, S + 1)}
    tokens = edit("body", data["tokens"][split])
    starts, sentence_y = data["token_starts"][split], data["y"][split]
    out["body"] = (tokens, data["token_y"][split])
    out["body_mean"] = (np.add.reduceat(tokens, starts) / np.diff(np.append(starts, len(tokens)))[:, None],
                        sentence_y)
    return out


def leak(data, split, erasers=None):
    return {name: cv_auc(x, y) for name, (x, y) in views(data, split, erasers).items()}


def worst(aucs):
    name = max(aucs, key=lambda c: abs(aucs[c] - 0.5))
    return name, abs(aucs[name] - 0.5)


# ------------------------------------------------------------------ erasers
def fit_erasers(data, fit_splits, ridge):
    y = np.concatenate([data["y"][s] for s in fit_splits])
    out = {f"suffix_{k}": LinearEraser(np.concatenate([data["suffix"][s][:, k - 1] for s in fit_splits]), y, ridge)
           for k in range(1, data["suffix_len"] + 1)}
    merged = {key: sum(data["body_stats"][s][key] for s in fit_splits) for key in ("n", "sy", "sx", "sxy", "sxx")}
    mu, cov, cross, _ = token_moments(merged)
    out["body"] = LinearEraser.from_moments(mu, cov, cross, ridge)
    return out, merged


def fmt(aucs):
    name, dev = worst(aucs)
    return f"worst {name} AUC {aucs[name]:.3f} (max deviation {dev:.3f})"


def first_sentences(data, split, n):
    """The first n sentences of a split, with their sampled tokens (rows are grouped by sentence)."""
    n = min(n, len(data["y"][split]) - 1)
    cut = data["token_starts"][split][n]
    return {"suffix_len": data["suffix_len"], "suffix": {split: data["suffix"][split][:n]},
            "y": {split: data["y"][split][:n]}, "tokens": {split: data["tokens"][split][:cut]},
            "token_y": {split: data["token_y"][split][:cut]}, "token_starts": {split: data["token_starts"][split][:n]}}


def stage_diagnose(save):
    data = load_layer(20)
    erasers, _ = fit_erasers(data, ("train",), 1e-2)
    res = {"raw_on_eval": leak(data, "eval"),
           "in_sample_train_sentences": leak(first_sentences(data, "train", 2000), "train", erasers),
           "held_out_eval_sentences": leak(data, "eval", erasers)}
    print("layer 20, ridge 0.01, fit on train:")
    for k, v in res.items():
        print(f"  {k:28s}: {fmt(v)}", flush=True)
    save("diagnose", res)


def stage_select(save):
    table = {}
    layers = [l for l in SELECT_LAYERS if (REFIT_DIR / f"L{l}.pt").exists()]
    for layer in layers:
        data = load_layer(layer)
        for ridge in RIDGES:
            erasers, _ = fit_erasers(data, ("train",), ridge)
            aucs = leak(data, "eval", erasers)
            table[f"L{layer}_ridge{ridge}"] = aucs
            print(f"layer {layer} ridge {ridge:g}: {fmt(aucs)}", flush=True)
    score = {r: float(np.mean([worst(table[f"L{l}_ridge{r}"])[1] for l in layers])) for r in RIDGES}
    chosen = min(score, key=score.get)
    print("mean worst deviation per ridge:", {r: round(v, 3) for r, v in score.items()}, "-> chosen", chosen)
    save("select", {"table": table, "mean_worst_deviation": {str(r): v for r, v in score.items()}, "chosen": chosen})
    return chosen


def stage_final(ridge, layers, save):
    maps = {"prefix_len": None, "suffix_len": None, "layers": {}}
    final = {}
    for layer in layers:
        data = load_layer(layer)
        maps["prefix_len"], maps["suffix_len"] = data["prefix_len"], data["suffix_len"]
        old, _ = fit_erasers(data, ("train",), 1e-2)
        new, merged = fit_erasers(data, ("train", "eval"), ridge)
        before, after = leak(data, "test", old), leak(data, "test", new)
        final[f"L{layer}"] = {"old_eraser_on_test": before, "new_eraser_on_test": after,
                              "pass": worst(after)[1] <= MAX_DEVIATION}
        print(f"layer {layer} on test: old {fmt(before)} | new {fmt(after)}", flush=True)
        maps["layers"][layer] = {}
        for k in range(1, data["suffix_len"] + 1):
            x = np.concatenate([data["suffix"][s][:, k - 1] for s in ("train", "eval")])
            y = np.concatenate([data["y"][s] for s in ("train", "eval")])
            real, control, info = token_erasers(stats_from_arrays(x, y), ridge)
            maps["layers"][layer][f"suffix_{k}"] = {"real": real.affine(), "control": control.affine(), "info": info}
        real, control, info = token_erasers(merged, ridge)
        maps["layers"][layer]["body"] = {"real": real.affine(), "control": control.affine(), "info": info}
    torch.save(maps, ERASERS_V2)
    save("final", {"ridge": ridge, "layers": final})


def stage_model(layers):
    maps = torch.load(ERASERS_V2, weights_only=False)
    rows = load_data_rows()["test"]
    runner = ConditionRunner(rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int), "",
                             RESULTS / "erase_clean_model.json", RESULTS / "erase_clean_responses.json", FP32)
    runner.record("raw")
    for l in sorted(layers, reverse=True):
        runner.record(f"v2_L{l}_last_only_erase", last_only_adapter(maps, l, "real"), l)
        if l != 35:
            runner.record(f"v2_L{l}_all_positions_erase", all_positions_adapter(maps, l, "real"), l)
    runner.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "diagnose", "select", "final", "model", "all"], default="all")
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--ridge", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    layers = args.layers or LAYERS
    results = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save(key, value):
        results[key] = value
        OUT.write_text(json.dumps(results, indent=2))

    if args.stage in ("extract", "all") and not all((REFIT_DIR / f"L{l}.pt").exists() for l in layers):
        extract(layers, 96 if args.smoke else None)
    if args.stage in ("diagnose", "all"):
        stage_diagnose(save)
    ridge = args.ridge
    if args.stage in ("select", "all"):
        ridge = stage_select(save)
    if args.stage in ("final", "all"):
        stage_final(ridge or results["select"]["chosen"], layers, save)
    if args.stage in ("model", "all"):
        stage_model(layers)


if __name__ == "__main__":
    main()
