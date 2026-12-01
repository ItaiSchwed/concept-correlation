"""Step 2 (switch test), strict version: set the humor coordinate of a WHOLE layer to P(funny) = 1% ... 99%.

For one layer L, every token slot (sentence_end indexing, 116 slots) gets its own rank-one edit
    x <- x + (z* - z) d,   z = (x - c) . d,   z* = the coordinate at which a per-cell calibration says P(funny) = p
so z* = 0 is plain erasure. The calibration is one 1-D logistic regression per (layer, slot) on the unedited TRAIN
projections z, class-balanced (so P = 50% means "no evidence either way", not the train prior).
Control: a random unit direction with the same centers, set to the same numeric z*.

  calibrate : train projections -> per-cell (a, b), results/switch_calibration.npz
  run       : full test (953), readout Humorous - Not, layers x targets, real vs control
  generate  : valid-response share under greedy generation (400-prompt subsample) at 1% and 99%
  venv/bin/python -u adapter_speed/layer_token_switch.py --stage calibrate|run|generate|all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32, prompt_edges  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from layer_token_eraser import LAYERS, Slotter, TokenPositionAdapter, readout, select_splits  # noqa: E402
from layer_token_validity import N_SAMPLE, generate, summarize  # noqa: E402
from train_smollm3 import format_prompt, load_data_rows, seed_all  # noqa: E402

KEYING, BATCH = "sentence_end", 16
P_LIST = [0.01, 0.1, 0.5, 0.9, 0.99]
CONTROL_P = (0.01, 0.99)
MAPS = HERE / "artifacts" / "per_cell_maps_sentence_end.pt"
CALIB = HERE / "results" / "switch_calibration.npz"
TRAIN_Z = HERE / "artifacts" / "switch_train_z.pt"  # cached projections: the pass over train takes ~10 min
RUN_OUT = HERE / "results" / "per_token_switch.json"
GEN_OUT = HERE / "results" / "per_token_switch_validity.json"


def setup():
    seed_all()
    model, tok = load_model("left", FP32)
    rows = load_data_rows()
    selected, _, max_position, _ = select_splits(tok, rows)
    prefix_len, suffix_len = prompt_edges(tok, rows["train"]["sentence"].tolist())
    return model, tok, selected, Slotter(KEYING, max_position + 1, prefix_len, suffix_len)


def train_projections(model, tok, selected, slotter, base):
    train, n_slots, dev = selected["train"], slotter.n_slots, model.device
    z = {l: np.full((len(train["labels"]), n_slots), np.nan, dtype=np.float32) for l in LAYERS}
    cent = {l: torch.as_tensor(base["real"][l]["center"], device=dev) for l in LAYERS}
    unit = {l: torch.as_tensor(base["real"][l]["direction"], device=dev) for l in LAYERS}
    captured, handles = {}, []
    for l in LAYERS:
        handles.append(model.model.layers[l].register_forward_hook(
            lambda m, a, o, l=l: captured.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach())))
    try:
        prompts = [format_prompt(tok, s) for s in train["sentences"]]
        for start in range(0, len(prompts), BATCH):
            enc = tok(prompts[start:start + BATCH], return_tensors="pt", padding=True).to(dev)
            mask = enc["attention_mask"].bool()
            with torch.inference_mode():
                model(**enc, position_ids=(mask.long().cumsum(-1) - 1).clamp(min=0), use_cache=False)
            rows, cols = mask.nonzero(as_tuple=True)
            slot = slotter(mask)[rows, cols]
            for l in LAYERS:
                h = captured[l][rows, cols].float()
                z[l][rows.cpu().numpy() + start, slot.cpu().numpy()] = (
                    ((h - cent[l][slot]) * unit[l][slot]).sum(-1).cpu().numpy())
            if start % 1024 == 0:
                print(f"projections {start}/{len(prompts)}", flush=True)
    finally:
        for h in handles:
            h.remove()
    torch.save(z, TRAIN_Z)
    return z


def calibrate(model, tok, selected, slotter, base):
    """Per-(layer, slot) calibration. Prefix slots hold identical tokens in every prompt, so they carry no humor
    information: they get no calibration and are left unedited by the set-value experiment."""
    labels = selected["train"]["labels"]
    z = torch.load(TRAIN_Z, weights_only=False) if TRAIN_Z.exists() else train_projections(model, tok, selected, slotter, base)
    out = {"prefix_len": np.array(slotter.prefix_len)}
    for l in LAYERS:
        a, b = np.ones(slotter.n_slots), np.zeros(slotter.n_slots)
        m0, m1 = np.zeros(slotter.n_slots), np.zeros(slotter.n_slots)
        for s in range(slotter.prefix_len, slotter.n_slots):
            ok = np.isfinite(z[l][:, s])
            x, y = z[l][ok, s].astype(np.float64), labels[ok]
            mu, sd = x.mean(), x.std() + 1e-9
            fit = LogisticRegression(C=1.0, class_weight="balanced").fit(((x - mu) / sd)[:, None], y)
            a[s] = fit.coef_[0, 0] / sd
            b[s] = fit.intercept_[0] - fit.coef_[0, 0] * mu / sd
            m0[s], m1[s] = x[y == 0].mean(), x[y == 1].mean()
        if (a[slotter.prefix_len:] <= 0).any():
            raise RuntimeError(f"L{l}: calibration slope not positive in a sentence/template slot")
        out.update({f"a_{l}": a, f"b_{l}": b, f"m0_{l}": m0, f"m1_{l}": m1})
        zt = lambda p: (np.log(p / (1 - p)) - b) / a  # noqa: E731
        print(f"L{l} readout slot: plain mean {m0[71]:+.2f}, funny mean {m1[71]:+.2f} | z* at P=1%/50%/99%: "
              f"{zt(.01)[71]:+.2f}/{zt(.5)[71]:+.2f}/{zt(.99)[71]:+.2f}", flush=True)
    np.savez(CALIB, **out)


def set_maps(base, calib, layer, p, kind):
    entry = base[kind][layer]
    target = (np.log(p / (1 - p)) - calib[f"b_{layer}"]) / calib[f"a_{layer}"]
    strength = entry["strength"].copy()
    strength[:int(calib["prefix_len"])] = 0.0  # prefix slots: no calibration, left unedited
    return {layer: {"center": entry["center"], "direction": entry["direction"], "strength": strength,
                    "target": target.astype(np.float32)}}


def follow_mcc(score_off, score_on):
    """MCC between the requested setting (1% -> 0, 99% -> 1) and the answer, pooled over every test prompt."""
    intended = np.r_[np.zeros(len(score_off)), np.ones(len(score_on))]
    answered = np.r_[score_off > 0, score_on > 0].astype(int)
    return float(matthews_corrcoef(intended, answered))


def run(model, tok, selected, slotter, base):
    calib = np.load(CALIB)
    test = selected["test"]
    results = {"metadata": {"n_test": len(test["labels"]), "targets": P_LIST, "keying": KEYING,
                            "calibration": "per-cell 1-D logistic, class-balanced, on train projections"},
               "raw": readout(model, tok, test["sentences"], test["labels"], {}, [], slotter),
               "layers": {}}
    print("raw", results["raw"], flush=True)
    for layer in LAYERS:
        entry = results["layers"][str(layer)] = {"real": {}, "control": {}, "scores": {}}
        for kind, plist in (("real", P_LIST), ("control", CONTROL_P)):
            for p in plist:
                result, scores = readout(model, tok, test["sentences"], test["labels"],
                                         set_maps(base, calib, layer, p, kind), [layer], slotter, return_scores=True)
                entry[kind][str(p)] = result
                entry["scores"][f"{kind}_{p}"] = scores
                print(f"L{layer} {kind} P={p}: P(H|funny)={result['p_humorous_given_funny']:.2f} "
                      f"P(H|plain)={result['p_humorous_given_plain']:.2f}", flush=True)
        for kind in ("real", "control"):
            entry[f"follow_mcc_{kind}"] = follow_mcc(entry["scores"][f"{kind}_0.01"], entry["scores"][f"{kind}_0.99"])
        print(f"L{layer} follow MCC real {entry['follow_mcc_real']:.3f} control {entry['follow_mcc_control']:.3f}", flush=True)
        entry.pop("scores")
        RUN_OUT.write_text(json.dumps(results, indent=2))


def generate_stage(model, tok, selected, slotter, base):
    calib = np.load(CALIB)
    test = selected["test"]
    pick = np.sort(np.random.default_rng(0).choice(len(test["labels"]), N_SAMPLE, replace=False))
    sentences, labels = [test["sentences"][i] for i in pick], test["labels"][pick]
    results = {"raw": summarize(generate(model, tok, sentences, None), labels)}
    for layer in LAYERS:
        for kind in ("real", "control"):
            for p in CONTROL_P:
                adapter = TokenPositionAdapter(set_maps(base, calib, layer, p, kind), [layer], slotter)
                adapter.install(model, only_prefill=True)
                try:
                    responses = generate(model, tok, sentences, adapter)
                finally:
                    adapter.remove()
                out = results[f"L{layer}_{kind}_P{p}"] = summarize(responses, labels)
                out["says_humorous_given_funny"] = float(np.mean([r.strip().lower().startswith("hum")
                                                                  for r, y in zip(responses, labels) if y == 1]))
                out["says_humorous_given_plain"] = float(np.mean([r.strip().lower().startswith("hum")
                                                                  for r, y in zip(responses, labels) if y == 0]))
                print(f"L{layer} {kind} P={p}: valid {out['valid_rate']:.3f} H|funny {out['says_humorous_given_funny']:.2f} "
                      f"H|plain {out['says_humorous_given_plain']:.2f}", flush=True)
                GEN_OUT.write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("calibrate", "run", "generate", "all"), default="all")
    args = parser.parse_args()
    model, tok, selected, slotter = setup()
    base = torch.load(MAPS, weights_only=False)["maps"]
    if args.stage in ("calibrate", "all"):
        calibrate(model, tok, selected, slotter, base)
    if args.stage in ("run", "all"):
        run(model, tok, selected, slotter, base)
    if args.stage in ("generate", "all"):
        generate_stage(model, tok, selected, slotter, base)


if __name__ == "__main__":
    main()
