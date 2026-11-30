"""Step 6.7: do nonlinear probes still read humor after the `sentence_end` single-layer edit?

For each edited layer L (all token positions edited, one map per slot) we extract the last-token state
  edited: output of layer L right after the edit (the readout token's own state)
  final : output of layer 35 with the edit upstream (what the last layer hands to the unembedding)
for three conditions (raw, humor eraser, random-direction control with the same centers) on the SAME sentences,
then train fresh probes on edited TRAIN states and score held-out TEST states:
  ridge  : StandardScaler -> Ridge(alpha=100), score = regression output   (as in wall_probe.py)
  mlp    : StandardScaler -> clip(+-8) -> MLP(128, alpha 0.1, early stopping), 3 seeds (as in wall_probe.py)
Because only layer L is edited, the last token's state at layer L depends on its own slot's map only; the downstream
`final` state depends on the edits at all positions.

  venv/bin/python -u adapter_speed/layer_token_probe.py [--train-n 3000]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32, prompt_edges  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from layer_token_eraser import LAYERS, Slotter, TokenPositionAdapter, select_splits  # noqa: E402
from train_smollm3 import format_prompt, load_data_rows, seed_all  # noqa: E402

KEYING, FINAL_LAYER, BATCH, MLP_SEEDS = "sentence_end", 35, 16, (0, 1, 2)
MAPS = HERE / "artifacts" / "per_cell_maps_sentence_end.pt"
OUT = HERE / "results" / "per_token_probe.json"
FEATURES = HERE / "artifacts" / "probe_features"


def extract(model, tok, sentences, adapter, sites):
    """Last physical column of each site's output (left padding: that is the readout token)."""
    store, handles = {}, []
    for layer in sites:  # registered AFTER the adapter hooks, so they see the edited output
        handles.append(model.model.layers[layer].register_forward_hook(
            lambda m, a, o, layer=layer: store.__setitem__(layer, (o[0] if isinstance(o, tuple) else o)[:, -1].float().cpu())))
    features = {layer: [] for layer in sites}
    try:
        for start in range(0, len(sentences), BATCH):
            enc = tok([format_prompt(tok, s) for s in sentences[start:start + BATCH]], return_tensors="pt",
                      padding=True).to(model.device)
            if adapter is not None:
                adapter.prepare(enc["attention_mask"])
            with torch.inference_mode():
                model(**enc, position_ids=(enc["attention_mask"].cumsum(-1) - 1).clamp(min=0), use_cache=False,
                      logits_to_keep=1)
            for layer in sites:
                features[layer].append(store[layer].numpy())
    finally:
        for h in handles:
            h.remove()
    return {layer: np.concatenate(v) for layer, v in features.items()}


def clip_standardized(values):
    return np.clip(values, -8.0, 8.0)


def score(probe, tr_x, tr_y, te_x, te_y):
    probe.fit(tr_x, tr_y)
    if hasattr(probe, "predict_proba"):
        s, pred = probe.predict_proba(te_x)[:, 1], probe.predict(te_x)
    else:
        s = np.asarray(probe.predict(te_x)).reshape(-1)
        pred = (s >= 0.5).astype(int)
    return float(roc_auc_score(te_y, s)), float(matthews_corrcoef(te_y, pred))


def probe_pair(tr_x, tr_y, te_x, te_y):
    ridge = score(make_pipeline(StandardScaler(), Ridge(alpha=100.0)), tr_x, tr_y, te_x, te_y)
    mlps = np.array([score(make_pipeline(StandardScaler(), FunctionTransformer(clip_standardized),
                                         MLPClassifier(hidden_layer_sizes=(128,), alpha=0.1, early_stopping=True,
                                                       max_iter=200, random_state=seed)), tr_x, tr_y, te_x, te_y)
                     for seed in MLP_SEEDS])
    return {"ridge_auc": ridge[0], "ridge_mcc": ridge[1], "mlp_auc": float(mlps[:, 0].mean()),
            "mlp_auc_sd": float(mlps[:, 0].std()), "mlp_mcc": float(mlps[:, 1].mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-n", type=int, default=3000)
    args = parser.parse_args()
    seed_all()
    model, tok = load_model("left", FP32)
    rows = load_data_rows()
    selected, _, max_position, _ = select_splits(tok, rows)
    prefix_len, suffix_len = prompt_edges(tok, rows["train"]["sentence"].tolist())
    slotter = Slotter(KEYING, max_position + 1, prefix_len, suffix_len)
    maps = torch.load(MAPS, weights_only=False)["maps"]
    pick = np.sort(np.random.default_rng(0).choice(len(selected["train"]["labels"]), args.train_n, replace=False))
    train_s, train_y = [selected["train"]["sentences"][i] for i in pick], selected["train"]["labels"][pick]
    test_s, test_y = selected["test"]["sentences"], selected["test"]["labels"]
    FEATURES.mkdir(parents=True, exist_ok=True)
    results = {"metadata": {"train_n": args.train_n, "test_n": len(test_y), "keying": KEYING,
                            "mlp_seeds": list(MLP_SEEDS)}}

    def run_condition(name, adapter, sites):
        train_f = extract(model, tok, train_s, adapter, sites)
        test_f = extract(model, tok, test_s, adapter, sites)
        for site in sites:
            key = f"{name}@L{site}"
            results[key] = probe_pair(train_f[site], train_y, test_f[site], test_y)
            torch.save({"train": train_f[site], "test": test_f[site]}, FEATURES / f"{name}_at_L{site}.pt")
            print(key, results[key], flush=True)
        OUT.write_text(json.dumps(results, indent=2))

    run_condition("raw", None, LAYERS)  # raw states at every site we will compare against
    for layer in LAYERS:
        sites = sorted({layer, FINAL_LAYER})
        for kind in ("real", "control"):
            adapter = TokenPositionAdapter(maps[kind], [layer], slotter).install(model, only_prefill=True)
            try:
                run_condition(f"{kind}_edit_L{layer}", adapter, sites)
            finally:
                adapter.remove()


if __name__ == "__main__":
    main()
