"""Linear and nonlinear probes on states after the sparse multi-layer erasure wall.

Compare fresh probes on the last-token state at layer 10 with no edit vs the L10-35 all-position wall.
The wall uses the same v2 adapters as the model-level run. Probe train/test inputs stay sentence-grouped.

  venv/bin/python -u adapter_speed/wall_probe.py
"""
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
from erase_recovery import add_capture_hooks, forward  # noqa: E402
from erase_sweep import load_model  # noqa: E402
from train_smollm3 import DEVICE, load_data_rows, seed_all  # noqa: E402
from wall_eraser import LAYERS, MAP_PATH, PositionWall  # noqa: E402

OUT = HERE / "results" / "wall_probe_stable.json"
LAYER = 10
WALL_STARTS = [10, 5]


def apply_affine(states, affine):
    matrix, bias = affine
    return states @ np.asarray(matrix).T + np.asarray(bias)


def extract_states(rows, model, tok, adapter=None):
    sentences = rows["sentence"].tolist()
    labels = rows["gold"].to_numpy().astype(int)
    store = {}
    handles = add_capture_hooks(model, [LAYER], store)
    features = []
    for start in range(0, len(sentences), 16):
        mask = forward(model, tok, sentences, start, adapter)
        hidden = store[LAYER].float()
        # load_model("left") pads on the left; generate() reads the final physical column.
        # Using mask.sum()-1 here would select the wrong token in left-padded batches.
        features.append(hidden[:, -1].cpu().numpy())
        if start % 512 == 0:
            print(f"extract: {start}/{len(sentences)}", flush=True)
    for handle in handles:
        handle.remove()
    return np.concatenate(features), labels


def extract_conditions():
    maps = torch.load(MAP_PATH, weights_only=False)
    train, test = load_data_rows()["train"], load_data_rows()["test"]
    model, tok = load_model("left", torch.float32)
    results = {}
    train_x, train_y = extract_states(train, model, tok)
    test_x, test_y = extract_states(test, model, tok)
    results["raw"] = (train_x, train_y, test_x, test_y)
    for start_layer in WALL_STARTS:
        adapter = PositionWall(maps, [l for l in LAYERS if l >= start_layer], "real")
        adapter.install(model, only_prefill=True)
        train_x, train_y = extract_states(train, model, tok, adapter)
        test_x, test_y = extract_states(test, model, tok, adapter)
        adapter.remove()
        results[f"wall_L{start_layer}_35"] = (train_x, train_y, test_x, test_y)
    return results


def clip_standardized(values):
    return np.clip(values, -8.0, 8.0)


def feature_diagnostics(train_x, test_x):
    if not np.isfinite(train_x).all() or not np.isfinite(test_x).all():
        raise ValueError("captured probe features contain non-finite values")
    mean, scale = train_x.mean(0), train_x.std(0) + 1e-6
    standardized = (test_x - mean) / scale
    return {"train_abs_max": float(np.max(np.abs(train_x))),
            "test_abs_max": float(np.max(np.abs(test_x))),
            "test_standardized_abs_max": float(np.max(np.abs(standardized))),
            "test_standardized_p99": float(np.quantile(np.abs(standardized), 0.99))}


def score_probe(make_probe, train_x, train_y, test_x, test_y):
    probe = make_probe()
    probe.fit(train_x, train_y)
    if hasattr(probe, "predict_proba"):
        score = probe.predict_proba(test_x)[:, 1]
        pred = probe.predict(test_x)
    else:
        score = np.asarray(probe.predict(test_x)).reshape(-1)
        pred = (score >= 0.5).astype(int)
    return {"auc": float(roc_auc_score(test_y, score)),
            "mcc": float(matthews_corrcoef(test_y, pred))}


def main():
    seed_all()
    splits = extract_conditions()
    results = {}
    feature_cache = {"train_y": splits["raw"][1], "test_y": splits["raw"][3]}
    for condition, (tr_x, tr_y, te_x, te_y) in splits.items():
        diagnostics = feature_diagnostics(tr_x, te_x)
        results[condition] = {
            "feature_diagnostics": diagnostics,
            "linear_ridge": score_probe(lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
                tr_x, tr_y, te_x, te_y),
            "mlp_standardized_clipped": score_probe(lambda: make_pipeline(
                StandardScaler(), FunctionTransformer(clip_standardized),
                MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-1, early_stopping=True,
                              max_iter=200, random_state=0)), tr_x, tr_y, te_x, te_y),
        }
        print(condition, results[condition], flush=True)
        feature_cache[f"{condition}_train_x"] = tr_x
        feature_cache[f"{condition}_test_x"] = te_x
        del tr_x, te_x
    np.savez_compressed(HERE / "results" / "wall_probe_features.npz", **feature_cache)
    OUT.write_text(json.dumps(results, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
