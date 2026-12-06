"""Does the edit-miss metric predict behaviour?  Behavioural erase with teacher A and teacher B alone (each fitted on half of the train prompts).

  run      generate (detect + compare, 400 test prompts) under: no edit, teacher A erase, teacher B erase   -> results/contextual_runs/s1half_*.json
  summary  detect gap P(Humorous | funny) - P(Humorous | plain), validity, accuracy; next to the full teacher, its random-direction control and the raw model

  venv/bin/python -W ignore -u adapter_speed/s1_half_teacher_behavior.py --stage run|summary
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402
import multitask_erase as mt  # noqa: E402
from multitask_prompts import anatomy  # noqa: E402
from s1_noise_ceiling import HALF  # noqa: E402

CONDITIONS = ["s1half_raw", "s1half_A_erase", "s1half_B_erase"]
REFERENCE = ["s1half_raw", "teacher_erase", "teacher_ctl", "s1half_A_erase", "s1half_B_erase"]


def run():
    mt.seed_all()
    layout = mt.load_layout(torch.load(ct.MAPS, weights_only=False))
    model, tok = mt.load_model("left", mt.FP32)
    rows = ct.eval_rows()
    spans = anatomy(tok, rows)
    halves = {n: torch.load(HALF(n), weights_only=False) for n in "AB"}

    def maps_of(half):
        real = {layer: {k: v.numpy() for k, v in halves[half]["maps"][layer].items()} for layer in ct.DENSE}
        return {"real": real, "control": real}

    def make(name):
        if name == "s1half_raw":
            return None
        return mt.make_adapter(maps_of(name.split("_")[1]), layout, ct.DENSE, "real", model)
    ct.run_conditions(model, tok, rows, spans, make, CONDITIONS, "")


def summary():
    gold = {r["id"]: r["gold"]["label"] for r in ct.eval_rows() if r["task"] == "detect"}
    print(f"{'condition':<18}{'P(H|funny)':>11}{'P(H|plain)':>11}{'gap':>8}{'valid':>8}{'detect acc':>11}{'compare acc':>12}")
    for name in REFERENCE:
        path = ct.RUNS / f"{name}.json"
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        detect = run["detect"]
        said = lambda label: np.mean([r["score"].get("answer") == "humorous" for r in detect if gold[r["id"]] == label])  # noqa: E731
        valid = np.mean([r["score"]["json_ok"] for t in run.values() for r in t])
        acc = {t: np.mean([r["score"]["correct"] for r in run[t]]) for t in ("detect", "compare")}
        print(f"{name:<18}{said('humorous'):>11.3f}{said('not_humorous'):>11.3f}{said('humorous') - said('not_humorous'):>+8.3f}"
              f"{valid:>8.3f}{acc['detect']:>11.3f}{acc['compare']:>12.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("run", "summary"), required=True)
    {"run": run, "summary": summary}[parser.parse_args().stage]()
