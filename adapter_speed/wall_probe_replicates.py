"""Probe-stability sweep on saved raw/wall features from wall_probe.py.

The original MLP result is striking but the fit emitted numerical warnings. This script standardizes and clips
features, then varies MLP seed and L2 strength without rerunning the model. It uses the corrected, left-padding-
aware probe features saved by wall_probe.py (captured on the exact in-model path).
"""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "wall_probe_replicates.json"
SEEDS = [1, 2, 3, 4, 5]
ALPHAS = [0.01, 0.1, 1.0]


def clip_features(values):
    return np.clip(values, -6.0, 6.0)


def fit_score(train_x, train_y, test_x, test_y, seed, alpha):
    model = make_pipeline(
        StandardScaler(), FunctionTransformer(clip_features),
        MLPClassifier(hidden_layer_sizes=(128,), alpha=alpha, early_stopping=True,
                      max_iter=300, random_state=seed, n_iter_no_change=20),
    )
    model.fit(train_x, train_y)
    prob = model.predict_proba(test_x)[:, 1]
    pred = model.predict(test_x)
    return {"auc": float(roc_auc_score(test_y, prob)),
            "mcc": float(matthews_corrcoef(test_y, pred)),
            "iterations": int(model[-1].n_iter_)}


def main():
    base = json.loads((HERE / "results" / "wall_probe_stable.json").read_text())
    # The feature cache is written by wall_probe.py from corrected in-model captures.
    cache = HERE / "results" / "wall_probe_features.npz"
    if not cache.exists():
        raise FileNotFoundError(f"missing corrected feature cache: {cache}")
    data = np.load(cache)
    results = {"source_scores": base, "mlp_replicates": {}}
    conditions = ("raw", "wall_L10_35", "wall_L5_35")
    for condition in conditions:
        results["mlp_replicates"][condition] = {}
        for alpha in ALPHAS:
            rows = []
            for seed in SEEDS:
                row = fit_score(data[f"{condition}_train_x"], data["train_y"],
                                data[f"{condition}_test_x"], data["test_y"], seed, alpha)
                row.update({"seed": seed, "alpha": alpha})
                rows.append(row)
                print(condition, row, flush=True)
            results["mlp_replicates"][condition][str(alpha)] = rows
    OUT.write_text(json.dumps(results, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
