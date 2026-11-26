"""Why does erasing humor stop working at earlier layers? Two diagnostics, no generation (so no sampling noise).

Check 1 - is the linear erasure complete at every position?
  Apply the same all-positions edit as in the model test to saved layer-L states, then fit a FRESH linear
  probe on the edited states, separately per kind of position (last token, the template tokens after the
  sentence, sentence tokens, mean of the sentence tokens). Chance everywhere = the erasure is complete;
  a position that still reads high = the pooled eraser missed humor there.

Check 2 - where does humor come back?
  Run the model with the edit at layer L, capture the last token's state at later layers, and fit a fresh
  linear probe on each. A curve that starts at chance and climbs back = later layers recompute humor.

  venv/bin/python -u adapter_speed/erase_recovery.py --stage all          (add --smoke for a quick test)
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
from erase_all_positions import TOKEN_STATS, token_erasers  # noqa: E402
from erase_sweep import RIDGE, load_cache, load_model  # noqa: E402
from eval_ae_isolation import fit_probe, score  # noqa: E402
from fast_adapter import AllPositionsAdapter  # noqa: E402
from leace_baseline import LinearEraser  # noqa: E402
from train_smollm3 import DEVICE, format_prompt, load_data_rows, seed_all  # noqa: E402

EDIT_LAYERS = [30, 20, 15, 10]  # 30 = reference where the erasure worked
LAST_LAYER = 35
N_TRAIN = 2000  # train sentences used to fit the diagnostic probes
TAIL, BODY_SAMPLE = 5, 6  # template tokens before the last one; sentence tokens sampled per sentence
CLASSES = ["last", "tail", "body", "body_mean"]
BATCH = 16


def depth_grid(edit_layer):
    """Layers at which the edited model's last-token state is probed."""
    return sorted(l for l in {edit_layer + k for k in (0, 1, 2, 3, 4, 6, 8, 10, 15)} | {LAST_LAYER}
                  if l <= LAST_LAYER)


def load_sentences(n_train, n_test=None):
    rows = load_data_rows()
    train, test = rows["train"].iloc[:n_train], rows["test"].iloc[:n_test]
    pack = lambda d: (d["sentence"].tolist(), d["gold"].to_numpy().astype(int))
    return pack(train), pack(test)


def erasers_for(layer, x_cache, y, saved):
    """The two erasers used in the all-positions model test: last token, and every other position."""
    last = LinearEraser(x_cache[layer]["train"], y["train"], RIDGE)
    other = token_erasers(saved["stats"][layer])[0]
    return last, other


def forward(model, tok, sentences, start, adapter=None):
    prompts = [format_prompt(tok, s) for s in sentences[start:start + BATCH]]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
    if adapter is not None:
        adapter.prepare(enc["attention_mask"])
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)  # what generate() would use under padding
    with torch.inference_mode():
        model(**enc, position_ids=pos, use_cache=False)
    return enc["attention_mask"]


def add_capture_hooks(model, layers, store):
    def make(layer):
        def hook(module, args, output):
            store[layer] = (output[0] if isinstance(output, tuple) else output).detach()
        return hook
    return [model.model.layers[l].register_forward_hook(make(l)) for l in layers]


# ----------------------------------------------------------------- check 1
def positions_stage(layers, n_train, n_test, out_path):
    seed_all()
    x_cache, y = load_cache()
    saved = torch.load(TOKEN_STATS, weights_only=False)
    prefix_len = saved["prefix_len"]
    model, tok = load_model("right")
    captured = {}
    handles = add_capture_hooks(model, layers, captured)
    rng = np.random.default_rng(0)
    data = {s: {l: {c: [] for c in CLASSES} for l in layers} for s in ("train", "test")}
    labels = {s: {c: [] for c in CLASSES} for s in ("train", "test")}
    for split, (sents, ys) in zip(("train", "test"), load_sentences(n_train, n_test)):
        for start in range(0, len(sents), BATCH):
            mask = forward(model, tok, sents, start)
            lengths = mask.sum(1).tolist()
            hs = {l: captured[l].float().cpu().numpy() for l in layers}
            for b, n in enumerate(lengths):
                body = list(range(prefix_len, n - TAIL - 1))
                if not body:
                    continue
                pick = rng.choice(body, size=min(BODY_SAMPLE, len(body)), replace=False)
                idx = {"last": [n - 1], "tail": list(range(n - TAIL - 1, n - 1)), "body": list(pick)}
                for cls, ix in idx.items():
                    labels[split][cls] += [int(ys[start + b])] * len(ix)
                labels[split]["body_mean"].append(int(ys[start + b]))
                for l in layers:
                    for cls, ix in idx.items():
                        data[split][l][cls].append(hs[l][b][ix])
                    data[split][l]["body_mean"].append(hs[l][b][body].mean(0, keepdims=True))
            if start % 512 == 0:
                print(f"positions {split}: {start}/{len(sents)}", flush=True)
    for h in handles:
        h.remove()
    results = {}
    for l in layers:
        last_eraser, other_eraser = erasers_for(l, x_cache, y, saved)
        results[l] = {}
        for cls in CLASSES:
            xtr, xte = (np.concatenate(data[s][l][cls]) for s in ("train", "test"))
            ytr, yte = (np.array(labels[s][cls]) for s in ("train", "test"))
            eraser = last_eraser if cls == "last" else other_eraser  # affine, so it commutes with the mean
            row = {}
            for name, (a, b) in {"raw": (xtr, xte),
                                 "edited": (eraser.erase(xtr), eraser.erase(xte))}.items():
                row[f"{name}_auc"], row[f"{name}_mcc"] = score(fit_probe(a, ytr), b, yte)
            row["n_train_vectors"], row["n_test_vectors"] = len(ytr), len(yte)
            results[l][cls] = row
            print(f"L{l} {cls}: {json.dumps(row)}", flush=True)
    merge_into(out_path, {"positions": results})


# ----------------------------------------------------------------- check 2
def recovery_stage(edit_layers, n_train, n_test, out_path):
    seed_all()
    x_cache, y = load_cache()
    saved = torch.load(TOKEN_STATS, weights_only=False)
    model, tok = load_model("left")
    splits = list(zip(("train", "test"), load_sentences(n_train, n_test)))
    results = {}
    for cond in [None] + list(edit_layers):
        grid = sorted({l for e in edit_layers for l in depth_grid(e)}) if cond is None else depth_grid(cond)
        adapter = None
        if cond is not None:  # installed first, so the capture hooks below see the edited output
            last, other = erasers_for(cond, x_cache, y, saved)
            adapter = AllPositionsAdapter([last.affine()], other.affine(), saved["prefix_len"]).install(
                model, only_prefill=True, layer=cond)
        captured = {}
        handles = add_capture_hooks(model, grid, captured)
        feats, ys = {s: {l: [] for l in grid} for s, _ in splits}, {}
        for split, (sents, y_split) in splits:
            ys[split] = y_split
            for start in range(0, len(sents), BATCH):
                forward(model, tok, sents, start, adapter)
                for l in grid:
                    feats[split][l].append(captured[l][:, -1].float().cpu().numpy())
        for h in handles:
            h.remove()
        if adapter is not None:
            adapter.remove()
        key = "no_edit" if cond is None else f"edit_L{cond}"
        results[key] = {}
        for l in grid:
            xtr, xte = (np.concatenate(feats[s][l]) for s in ("train", "test"))
            auc, mcc = score(fit_probe(xtr, ys["train"]), xte, ys["test"])
            results[key][l] = {"auc": auc, "mcc": mcc}
            print(f"{key} layer {l}: AUC {auc:.3f} MCC {mcc:.3f}", flush=True)
    merge_into(out_path, {"recovery": results})


# ------------------------------------------------------------------ output
def merge_into(path, new):
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(new)
    path.write_text(json.dumps(old, indent=2))


def report(path):
    r = json.loads(path.read_text())
    if "positions" in r:
        print("\nCheck 1: fresh linear probe AUC at the edited layer, by kind of position (0.5 = chance)")
        print("| Edit layer | Position | AUC before edit | AUC after edit |\n|---|---|---|---|")
        for layer, by_cls in r["positions"].items():
            for cls, row in by_cls.items():
                print(f"| {layer} | {cls} | {row['raw_auc']:.3f} | {row['edited_auc']:.3f} |")
    if "recovery" in r:
        print("\nCheck 2: fresh linear probe AUC on the last token at later layers (no edit = reference)")
        conds = list(r["recovery"])
        layers = sorted({int(l) for c in conds for l in r["recovery"][c]})
        print("| Probed layer | " + " | ".join(conds) + " |\n|---|" + "---|" * len(conds))
        for l in layers:
            cells = [f"{r['recovery'][c][str(l)]['auc']:.3f}" if str(l) in r["recovery"][c] else "" for c in conds]
            print(f"| {l} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["positions", "recovery", "report", "all"], default="all")
    ap.add_argument("--layers", type=int, nargs="*", default=EDIT_LAYERS)
    ap.add_argument("--smoke", action="store_true", help="tiny quick run, separate output file")
    args = ap.parse_args()
    n_train, n_test = (60, 40) if args.smoke else (N_TRAIN, None)
    out = HERE / "results" / ("erase_recovery_smoke.json" if args.smoke else "erase_recovery.json")
    if args.stage in ("positions", "all"):
        positions_stage(args.layers, n_train, n_test, out)
    if args.stage in ("recovery", "all"):
        recovery_stage(args.layers, n_train, n_test, out)
    report(out)


if __name__ == "__main__":
    main()
