"""Honest isolation check for an AE: can a FRESH probe still read humor after the concept is removed?

The trainer's "neutral" metric uses a frozen probe trained on original states. That probe is
fragile to calibration shift (it can collapse to "always Not" -> MCC 0 without any real removal).
Here we retrain probes on the transformed train states and score them on the held-out test split.

  venv/bin/python adapter_speed/eval_ae_isolation.py --seeds 5
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from search_smollm3_ae import load_datasets, seed_all, validation_objective  # noqa: E402
from train_smollm3 import ARTIFACTS, QWEN_BEST_HP  # noqa: E402
from trainers.ae_trainer import Trainer  # noqa: E402

OPTUNA_DIR = ARTIFACTS / "optuna"


def fit_probe(x_train, y_train):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(x_train, y_train)


def score(probe, x, y):
    return (float(roc_auc_score(y, probe.decision_function(x))),
            float(matthews_corrcoef(y, probe.predict(x))))


def transform(results, x, annotation=None):
    """Return (z_main, decoded-state) on CPU/float32; annotation=0 gives the 'neutral' state."""
    enc, dec = results.models.encoder.float().cpu().eval(), results.models.decoder.float().cpu().eval()
    with torch.inference_mode():
        z = enc(torch.as_tensor(x))
        z_main = z[:, :-1].clone().numpy()
        if annotation is not None:
            z[:, -1] = annotation
        return z_main, dec(z).numpy()


def isolation_report(results, data):
    x = {k: v.X.float().cpu().numpy() for k, v in data.items()}
    y = {k: v.y.cpu().numpy().astype(int) for k, v in data.items()}
    zm_tr, neutral_tr = transform(results, x["train"], annotation=0.0)
    zm_te, neutral_te = transform(results, x["test"], annotation=0.0)
    _, recon_te = transform(results, x["test"])
    raw_probe = fit_probe(x["train"], y["train"])          # frozen-style probe (trained on originals)
    neutral_probe = fit_probe(neutral_tr, y["train"])      # fresh probe on neutral states
    zmain_probe = fit_probe(zm_tr, y["train"])             # fresh probe on z_main only
    out = {"mse_recon": float(np.mean((recon_te - x["test"]) ** 2)),
           "mse_neutral": float(np.mean((neutral_te - x["test"]) ** 2))}
    for name, probe, feats in [("frozen_on_neutral", raw_probe, neutral_te),
                               ("fresh_on_neutral", neutral_probe, neutral_te),
                               ("fresh_on_zmain", zmain_probe, zm_te)]:
        out[name + "_auc"], out[name + "_mcc"] = score(probe, feats, y["test"])
    out["raw_probe_auc"], out["raw_probe_mcc"] = score(raw_probe, x["test"], y["test"])
    return out


def train(hp, data, seed, optuna_style):
    seed_all(seed)
    hp = {**copy.deepcopy(QWEN_BEST_HP), **hp, "num_epochs": 100}
    kwargs = {}
    if optuna_style:  # same checkpoint selection the search used (validation-only)
        rate = float(data["train"].y.float().mean().item())
        kwargs["selection_objective"] = lambda s: validation_objective(s, rate)[0]
    return Trainer().train_model(_as_datasets(data), transformation=None, evaluate_test=False,
                                 **hp, **kwargs)


def _as_datasets(data):
    from modules.structs import Datasets
    return Datasets(train=data["train"], eval=data["eval"], test=data["test"])


def summarize(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    ds = load_datasets()
    data = {"train": ds.train, "eval": ds.eval, "test": ds.test}
    winner = json.loads((OPTUNA_DIR / "final_selected.json").read_text())["params"]
    arms = {"qwen_hp_baseline": (QWEN_BEST_HP, False), "optuna_trial26": (winner, True)}
    report = {}
    for arm, (hp, optuna_style) in arms.items():
        rows = []
        for seed in range(args.seeds):
            rows.append(isolation_report(train(hp, data, 1000 + seed, optuna_style), data))
            print(arm, seed, json.dumps(rows[-1]), flush=True)
        report[arm] = {"per_seed": rows, "mean_sd": summarize(rows)}
    out = HERE / "results" / "ae_isolation_comparison.json"
    out.write_text(json.dumps(report, indent=2))
    print("saved", out)
    for arm, r in report.items():
        print("\n==", arm)
        for k, (m, s) in r["mean_sd"].items():
            print(f"  {k:26s} {m:7.3f} +- {s:.3f}")


if __name__ == "__main__":
    main()
