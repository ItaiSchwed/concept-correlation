"""AE model-level test, redone with true greedy decoding in a float32 model.

Adds the two trained autoencoders to the clean results file, so they are scored on exactly the same raw baseline
as the closed-form erasers (erase_clean.py):
  * "original": the Qwen-hyperparameter AE (retrained, seed 42; the first one was overwritten by the search)
  * "optuna"  : the search winner (trial 26), loaded from training_results.dill
Each is applied at layer 35, prefill-only and at every decode step, using the neutral edit (annotation = 0).

  venv/bin/python -u adapter_speed/ae_greedy_eval.py
"""
import sys
from pathlib import Path

import dill
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32, MODEL_OUT, RESPONSES_OUT  # noqa: E402
from erase_sweep import ConditionRunner  # noqa: E402
from eval_ae_isolation import train  # noqa: E402
from fast_adapter import FusedAdapter  # noqa: E402
from search_smollm3_ae import load_datasets  # noqa: E402
from train_smollm3 import AE_PATH, QWEN_BEST_HP, load_data_rows  # noqa: E402

LAYER = 35


def ae_adapter(res):
    return FusedAdapter(res, mode="neutral", fp32=True, padding_side="left")


def main():
    ds = load_datasets()
    original = train(QWEN_BEST_HP, {"train": ds.train, "eval": ds.eval, "test": ds.test}, 42, False)
    with AE_PATH.open("rb") as f:
        optuna = dill.load(f)
    rows = load_data_rows()["test"]
    sentences, labels = rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int)
    runner = ConditionRunner(sentences, labels, "", MODEL_OUT, RESPONSES_OUT, FP32)
    runner.record("raw")
    for name, res in (("original", original), ("optuna", optuna)):
        runner.record(f"L{LAYER}_ae_{name}_prefill", ae_adapter(res), LAYER, only_prefill=True)
        runner.record(f"L{LAYER}_ae_{name}_all_steps", ae_adapter(res), LAYER, only_prefill=False)
    runner.save()
    print("\nAE model-level, float32 greedy (MCC counts invalid as Not)")
    for key, v in runner.results.items():
        if "_ae_" in key:
            print(f"| {key} | valid {v['valid_rate']:.1%} | says Humorous {v['says_humorous']:.0%} | "
                  f"MCC {v['invalid_as_not_mcc']:.2f} | mean tokens {v['mean_new_tokens']:.1f} |")


if __name__ == "__main__":
    main()
