"""Sparse multi-layer wall of position-specific humor erasers.

Apply the existing per-layer all-position affine maps in sequence during the same prefill. This is a thin
composition of the tested AllPositionsAdapter; it adds no new erasure rule. Outputs and controls are kept
separate from the single-layer sweep.

  venv/bin/python -u adapter_speed/wall_eraser.py --stage smoke|run|report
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
from erase_clean import FP32  # noqa: E402
from erase_sweep import ConditionRunner, SWEEP_DIR, load_model  # noqa: E402
from fast_adapter import AllPositionsAdapter  # noqa: E402
from train_smollm3 import load_data_rows, seed_all  # noqa: E402

MAP_PATH = SWEEP_DIR / "clean_erasers_v2.pt"
MODEL_OUT = HERE / "results" / "wall_model.json"
RESPONSES_OUT = HERE / "results" / "wall_responses.json"
LAYERS = [35, 30, 25, 20, 15, 10, 5]


class PositionWall:
    """Compose per-layer all-position edits as separate hooks on the corresponding decoder blocks."""

    def __init__(self, maps, layers, kind="real"):
        self.layers = list(layers)
        self.adapters = {
            layer: AllPositionsAdapter(
                [maps["layers"][layer][f"suffix_{k}"][kind] for k in range(1, maps["suffix_len"] + 1)],
                maps["layers"][layer]["body"][kind], maps["prefix_len"]
            ) for layer in self.layers
        }

    def install(self, model, only_prefill=True, layer=None):
        # The runner supplies a single layer for ordinary adapters; this wrapper owns all wall layers.
        for wall_layer, adapter in self.adapters.items():
            adapter.install(model, only_prefill=only_prefill, layer=wall_layer)
        return self

    def prepare(self, mask):
        for adapter in self.adapters.values():
            adapter.prepare(mask)

    def remove(self):
        for adapter in self.adapters.values():
            adapter.remove()


def make_runner(n=None, smoke=False):
    rows = load_data_rows()["test"]
    if n:
        rows = rows.iloc[:n]
    suffix = "_wall_smoke" if smoke else ""
    return ConditionRunner(rows["sentence"].tolist(), rows["gold"].to_numpy().astype(int), suffix,
                           MODEL_OUT, RESPONSES_OUT, FP32)


def run_smoke():
    """A one-layer wall must exactly reproduce its single-layer all-position result."""
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    layer, n = 30, 24
    runner = make_runner(n=n, smoke=True)
    _, model, tok, record = runner.results, runner.model, runner.tok, runner.record
    wall = PositionWall(maps, [layer], "real")
    record("raw")
    record(f"wall_L{layer}_single", wall, layer)
    reference = json.loads(RESPONSES_OUT.with_name("erase_clean_responses.json").read_text())[
        f"v2_L{layer}_all_positions_erase"][:n]
    observed = runner.responses[f"wall_L{layer}_single"]
    agree = sum(a == b for a, b in zip(reference, observed)) / n
    print(f"one-layer wall exact response agreement with v2 L{layer} all-position: {agree:.3f}", flush=True)
    if agree != 1.0:
        raise AssertionError("one-layer wall differs from the existing single-layer adapter")


def run_walls():
    seed_all()
    maps = torch.load(MAP_PATH, weights_only=False)
    runner = make_runner()
    _, model, tok, record = runner.results, runner.model, runner.tok, runner.record
    record("raw")
    for start in (10, 5):
        layers = [layer for layer in LAYERS if layer >= start]
        for kind, label in (("real", "erase"), ("control", "matched_control")):
            wall = PositionWall(maps, layers, kind)
            key = f"wall_L{start}_{label}"
            record(key, wall, max(layers))
            del wall
        # Single-layer anchors make the comparison explicit in this results file.
        for layer in (start, 35):
            if layer not in layers:
                continue
            adapter = PositionWall(maps, [layer], "real")
            record(f"single_L{layer}_erase", adapter, layer)
            del adapter
    runner.save()


def report():
    results = json.loads(MODEL_OUT.read_text())
    print("| Condition | Valid | MCC | Says humorous |")
    print("|---|---:|---:|---:|")
    for key, row in results.items():
        if isinstance(row, dict) and "valid_mcc" in row:
            print(f"| {key} | {row['valid_rate']:.1%} | {row['invalid_as_not_mcc']:.3f} | {row['says_humorous']:.1%} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "run", "report"), default="run")
    args = parser.parse_args()
    if args.stage == "smoke":
        run_smoke()
    elif args.stage == "run":
        run_walls()
    else:
        report()


if __name__ == "__main__":
    main()
