"""Bounded Optuna search for SmolLM3's last-token AE; validation-only selection.

This deliberately does not rank trials using test metrics. Every candidate is trained on the
same cached train/eval split and scored using validation metrics from Trainer._evaluate.
After search, top configs are repeated over multiple seeds; the winner is then retrained once
and evaluated on the held-out test set for the final report.

Run/resume:
  venv/bin/python -u adapter_speed/search_smollm3_ae.py --trials 40
  venv/bin/python -u adapter_speed/search_smollm3_ae.py --stage repeats --top 3 --seeds 3
  venv/bin/python -u adapter_speed/search_smollm3_ae.py --stage finalize --trial 12
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import dill
import numpy as np
import optuna
import torch

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from modules.structs import Datasets, DatasetData
from trainers.ae_trainer import Trainer
from train_smollm3 import ARTIFACTS, HIDDEN_CACHE, AE_PATH, QWEN_BEST_HP

SEARCH_DIR = ARTIFACTS / "optuna"
TRIAL_DIR = SEARCH_DIR / "trials"
STUDY_DB = SEARCH_DIR / "study.sqlite3"
STUDY_NAME = "smollm3_layer35_last_token_v1"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
DTYPE = torch.bfloat16 if DEVICE.type == "mps" else torch.float32


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_datasets():
    with HIDDEN_CACHE.open("rb") as f:
        data = dill.load(f)
    def part(name):
        return DatasetData(X=data[name]["X"].to(DEVICE).to(DTYPE),
                           y=data[name]["y"].to(DEVICE).bool())
    return Datasets(train=part("train"), eval=part("eval"), test=part("test"))


def validation_objective(scores, positive_rate):
    """Minimize residual concept signal while retaining reconstruction + annotation utility.

    Dominant terms are |MCC| on z_main (the trainer's adversary) and neutral reconstruction
    (the independent original-data probe). Guardrails penalize destroying reconstructed signal,
    losing puller signal, or making reconstruction MSE excessive. All inputs are EVAL metrics.
    """
    adv = abs(float(scores["Adversarial"]["mcc"]))
    neutral = abs(float(scores["neutral"]["mcc"]))
    reconstructed = float(scores["reconstructed"]["mcc"])
    puller = float(scores["Puller"]["mcc"])
    mse = float(scores["AE"]["mse"])
    random_f1 = positive_rate / (0.5 + positive_rate)
    puller_f1 = float(scores["Puller"]["f1"])
    neutral_f1 = float(scores["neutral"]["f1"])
    random_f1_gap = max(random_f1, 1 - random_f1)
    # Positive is better. The strict main target is low residual leakage; bonuses remain small.
    value = -(0.65 * neutral + 0.35 * adv)
    value += 0.08 * max(0.0, reconstructed - 0.85)
    value += 0.05 * max(0.0, puller - 0.70)
    value -= 2.0 * max(0.0, 0.85 - reconstructed)
    value -= 1.0 * max(0.0, 0.70 - puller)
    value -= 5.0 * max(0.0, mse - 0.08)
    # Keep the reported chance-relative F1 diagnostics available for auditing.
    neutral_f1_distance = abs(neutral_f1 - random_f1) / random_f1_gap
    return value, {"objective": value, "adv_abs_mcc": adv, "neutral_abs_mcc": neutral,
                   "reconstructed_mcc": reconstructed, "puller_mcc": puller,
                   "puller_f1": puller_f1, "neutral_f1": neutral_f1,
                   "neutral_f1_distance_to_random": neutral_f1_distance, "ae_mse": mse,
                   "feasible_reconstruction": reconstructed >= 0.85 and mse <= 0.08,
                   "feasible_puller": puller >= 0.70}


def trial_hyperparameters(trial):
    hp = copy.deepcopy(QWEN_BEST_HP)
    hp.update({
        "lr": trial.suggest_float("lr", 1e-4, 1.5e-3, log=True),
        "adversarial_lr": trial.suggest_float("adversarial_lr", 3e-4, 1e-2, log=True),
        "lambda1": trial.suggest_float("lambda1", 0.1, 12.0, log=True),
        "lambda2": trial.suggest_float("lambda2", 0.25, 8.0, log=True),
        "adversarial_training_ratio": trial.suggest_int("adversarial_training_ratio", 1, 5),
        # Retain same latent width, epochs, batch, and training ratio as Qwen.
    })
    return hp


def run_search(n_trials=40, epochs=100, seed=42, study_name=STUDY_NAME):
    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    TRIAL_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_datasets()
    positive_rate = float(datasets.train.y.float().mean().item())
    trainer = Trainer()
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{STUDY_DB}",
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True),
    )
    # Keep a modest consistent compute budget; allow CLI to override.
    def objective(trial):
        trial_seed = seed + trial.number
        seed_all(trial_seed)
        hp = trial_hyperparameters(trial)
        hp["num_epochs"] = epochs
        t0 = time.perf_counter()
        def select_checkpoint(scores):
            objective, _metrics = validation_objective(scores, positive_rate)
            return objective
        result = trainer.train_model(
            datasets, transformation=None, evaluate_test=False,
            selection_objective=select_checkpoint, **hp,
        )
        value, metrics = validation_objective(result.best_scores.eval, positive_rate)
        metrics.update({"trial": trial.number, "seed": trial_seed,
                        "params": hp, "elapsed_s": time.perf_counter() - t0})
        # Persist each checkpoint separately. No test-score selection or logging here.
        with (TRIAL_DIR / f"trial_{trial.number:04d}.dill").open("wb") as f:
            dill.dump(result, f)
        (TRIAL_DIR / f"trial_{trial.number:04d}.json").write_text(json.dumps(metrics, indent=2))
        for key, val in metrics.items():
            if isinstance(val, (bool, int, float)):
                trial.set_user_attr(key, val)
        print("TRIAL_RESULT " + json.dumps(metrics), flush=True)
        return value

    study.optimize(objective, n_trials=n_trials, gc_after_trial=True, show_progress_bar=False)
    print("BEST", study.best_trial.number, study.best_value, study.best_trial.params)
    return study


def load_study(study_name=STUDY_NAME):
    return optuna.load_study(study_name=study_name, storage=f"sqlite:///{STUDY_DB}")


def repeat_top(top=3, seeds=3, epochs=100):
    study = load_study()
    completed = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
                       key=lambda t: t.value, reverse=True)[:top]
    datasets = load_datasets()
    trainer = Trainer()
    REPEAT_DIR = SEARCH_DIR / "repeats"
    REPEAT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    for rank, trial in enumerate(completed, 1):
        for repeat_seed in range(seeds):
            seed = 104729 + 1000 * trial.number + repeat_seed
            seed_all(seed)
            hp = copy.deepcopy(trial.params)
            hp.update({k: v for k, v in QWEN_BEST_HP.items() if k not in hp})
            hp["num_epochs"] = epochs
            def select_checkpoint(scores):
                return validation_objective(scores, float(datasets.train.y.float().mean().item()))[0]
            result = trainer.train_model(datasets, transformation=None, evaluate_test=False,
                                         selection_objective=select_checkpoint, **hp)
            # Selection uses validation only. Never rank repeat runs by test results.
            metrics = validation_objective(result.best_scores.eval,
                                           float(datasets.train.y.float().mean().item()))[1]
            row = {"trial": trial.number, "rank": rank, "seed": seed,
                   "params": hp, **metrics}
            with (REPEAT_DIR / f"trial_{trial.number:04d}_seed_{seed}.dill").open("wb") as f:
                dill.dump(result, f)
            summaries.append(row)
            print("REPEAT_RESULT " + json.dumps(row), flush=True)
    (REPEAT_DIR / "summary.json").write_text(json.dumps(summaries, indent=2))
    # aggregate validation values by config across seeds
    grouped = {}
    for row in summaries:
        grouped.setdefault(row["trial"], []).append(row)
    aggregate = []
    for trial_no, rows in grouped.items():
        aggregate.append({"trial": trial_no,
                          "mean_objective": float(np.mean([x["objective"] for x in rows])),
                          "sd_objective": float(np.std([x["objective"] for x in rows])),
                          "mean_neutral_abs_mcc": float(np.mean([x["neutral_abs_mcc"] for x in rows])),
                          "mean_adv_abs_mcc": float(np.mean([x["adv_abs_mcc"] for x in rows])),
                          "mean_reconstructed_mcc": float(np.mean([x["reconstructed_mcc"] for x in rows])),
                          "mean_puller_mcc": float(np.mean([x["puller_mcc"] for x in rows])),
                          "params": rows[0]["params"]})
    aggregate.sort(key=lambda x: x["mean_objective"], reverse=True)
    (REPEAT_DIR / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
    print("REPEAT_AGGREGATE", json.dumps(aggregate, indent=2))
    return aggregate


def finalize(trial_number=None, epochs=100, seed=2026):
    """Train chosen config once, then write its held-out test result exactly once."""
    REPEAT_DIR = SEARCH_DIR / "repeats"
    if trial_number is None:
        aggregate = json.loads((REPEAT_DIR / "aggregate.json").read_text())
        trial_number = aggregate[0]["trial"]
        hp = aggregate[0]["params"]
    else:
        trial = next(t for t in load_study().trials if t.number == trial_number)
        hp = trial.params
    hp = copy.deepcopy(hp)
    hp.update({k: v for k, v in QWEN_BEST_HP.items() if k not in hp})
    hp["num_epochs"] = epochs
    seed_all(seed)
    datasets = load_datasets()
    trainer = Trainer()
    def select_checkpoint(scores):
        return validation_objective(scores, float(datasets.train.y.float().mean().item()))[0]
    result = trainer.train_model(datasets, transformation=None, evaluate_test=True,
                                 selection_objective=select_checkpoint, **hp)
    # This is the one final test evaluation after configuration selection is complete.
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with AE_PATH.open("wb") as f:
        dill.dump(result, f)
    test_scores = result.best_scores.test
    report = {"selected_trial": trial_number, "seed": seed, "params": hp,
              "validation": validation_objective(result.best_scores.eval,
                  float(datasets.train.y.float().mean().item()))[1],
              "test_once": {k: test_scores[k] for k in
                  ["AE", "Puller", "Adversarial", "reconstructed", "neutral", "positive", "negative"]}}
    (SEARCH_DIR / "final_selected.json").write_text(json.dumps(report, indent=2, default=float))
    print("FINAL_SELECTED", json.dumps(report, indent=2, default=float))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["search", "repeats", "finalize"], default="search")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--trial", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--study-name", default=STUDY_NAME)
    args = ap.parse_args()
    if args.stage == "search":
        run_search(args.trials, args.epochs, args.seed, args.study_name)
    elif args.stage == "repeats":
        repeat_top(args.top, args.seeds, args.epochs)
    else:
        finalize(args.trial, args.epochs)


if __name__ == "__main__":
    main()
