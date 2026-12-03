"""Evaluate the all-layer, all-prompt-token humor erasure wall.

Reuses the 36-layer sentence_end maps fitted by flow_cells.py. The edit is applied to
prompt tokens only during prefill; generated tokens are untouched. A random-direction
wall is the matched control. Long prompts beyond the fitted 116-token support are
excluded rather than partially edited.

  venv/bin/python -u adapter_speed/dense_wall.py --stage smoke|run|report
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from erase_clean import FP32  # noqa: E402
from erase_sweep import ConditionRunner, load_model  # noqa: E402
from layer_token_eraser import Slotter, TokenPositionAdapter, select_splits  # noqa: E402
from train_smollm3 import MODEL_PATH, load_data_rows, seed_all  # noqa: E402

MAP_PATH = HERE / "artifacts" / "per_cell_maps_sentence_end.pt"
SINGLE_MAP_PATH = HERE / "artifacts" / "per_token_layer_maps_sentence_end.pt"
MODEL_OUT = HERE / "results" / "dense_wall_model.json"
RESPONSES_OUT = HERE / "results" / "dense_wall_responses.json"
LAYERS = list(range(36))
KEY = "dense_L0-35_erase"
CONTROL_KEY = "dense_L0-35_random_control"


class PrefillWall:
    """Adapt TokenPositionAdapter to ConditionRunner's adapter interface."""

    def __init__(self, maps, layers, slotter):
        self.adapter = TokenPositionAdapter(maps, layers, slotter)

    def install(self, model, only_prefill=True, layer=None):
        # The runner's layer argument is for ordinary single-layer adapters; this wall owns its layers.
        self.adapter.install(model, only_prefill=only_prefill)
        return self

    def prepare(self, mask):
        self.adapter.prepare(mask)

    def remove(self):
        self.adapter.remove()


def prepare_test(maps_path=MAP_PATH):
    """Match the map's prompt cap/keying and return a filtered test split."""
    maps_blob = torch.load(maps_path, map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    selected, excluded, max_position, support = select_splits(tok, load_data_rows())
    if maps_blob["keying"] != "sentence_end":
        raise ValueError(f"expected sentence_end maps, got {maps_blob['keying']!r}")
    if maps_blob["n_slots"] != max_position + 1:
        raise ValueError(
            f"map cap mismatch: maps have {maps_blob['n_slots']} slots, current data supports {max_position + 1}"
        )
    if maps_blob["layers"] != LAYERS:
        raise ValueError(f"expected maps for all layers 0..35, got {maps_blob['layers']}")
    return maps_blob, selected["test"], {
        "keying": maps_blob["keying"],
        "n_layers": len(LAYERS),
        "n_slots": maps_blob["n_slots"],
        "max_prompt_tokens": maps_blob["max_prompt_tokens"],
        "min_train_examples_per_class_and_slot": maps_blob["min_class_examples"],
        "test_excluded_for_length": excluded["test"],
        "test_n": len(selected["test"]["labels"]),
        "train_slot_support_min": int(support.min()),
        "edit_scope": "prompt prefill only; generated tokens untouched",
    }


def make_wall(maps_blob, kind):
    return PrefillWall(maps_blob["maps"][kind], LAYERS, Slotter(
        maps_blob["keying"], maps_blob["n_slots"], maps_blob["prefix_len"], maps_blob["suffix_len"]
    ))


def run_smoke():
    """One-layer cell maps must match the independent token-layer map artifact exactly."""
    seed_all()
    maps_blob, test, metadata = prepare_test()
    single_blob = torch.load(SINGLE_MAP_PATH, map_location="cpu", weights_only=False)
    if single_blob["keying"] != maps_blob["keying"] or single_blob["n_slots"] != maps_blob["n_slots"]:
        raise ValueError("single-layer and all-layer smoke maps use different slot definitions")
    test_sentences = test["sentences"][:24]
    test_labels = test["labels"][:24]
    runner = ConditionRunner(test_sentences, test_labels, "_dense_smoke", MODEL_OUT, RESPONSES_OUT, FP32)
    slotter = Slotter(maps_blob["keying"], maps_blob["n_slots"],
                      maps_blob["prefix_len"], maps_blob["suffix_len"])
    cell_map = PrefillWall(maps_blob["maps"]["real"], [35], slotter)
    token_map = PrefillWall(single_blob["maps"]["real"], [35], slotter)
    runner.record("cell_map_L35", cell_map, 35)
    runner.record("token_layer_map_L35", token_map, 35)
    first = runner.responses["cell_map_L35"]
    second = runner.responses["token_layer_map_L35"]
    agreement = sum(a == b for a, b in zip(first, second)) / len(first)
    print(f"single-layer response agreement: {agreement:.3f}; metadata={json.dumps(metadata)}", flush=True)
    if agreement != 1.0:
        raise AssertionError("all-layer map L35 differs from the existing single-layer map")


def run_wall():
    seed_all()
    maps_blob, test, metadata = prepare_test()
    runner = ConditionRunner(test["sentences"], test["labels"], "", MODEL_OUT, RESPONSES_OUT, FP32)
    runner.results["metadata"] = metadata
    runner.save()
    runner.record("raw")
    runner.record(KEY, make_wall(maps_blob, "real"), 35, only_prefill=True)
    runner.record(CONTROL_KEY, make_wall(maps_blob, "control"), 35, only_prefill=True)
    runner.save()


def report():
    if not MODEL_OUT.exists():
        raise FileNotFoundError(f"no dense-wall results yet: {MODEL_OUT}; run --stage smoke, then --stage run")
    results = json.loads(MODEL_OUT.read_text())
    metadata = results.get("metadata", {})
    print("| Condition | Valid | MCC | Says humorous | Mean generated tokens |")
    print("|---|---:|---:|---:|---:|")
    for key in ("raw", KEY, CONTROL_KEY):
        row = results.get(key)
        if row:
            print(f"| {key} | {row['valid_rate']:.1%} | {row['invalid_as_not_mcc']:.3f} "
                  f"| {row['says_humorous']:.1%} | {row['mean_new_tokens']:.2f} |")
    print("\nMetadata:", json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("smoke", "run", "report"), default="run")
    args = parser.parse_args()
    if args.stage == "smoke":
        run_smoke()
    elif args.stage == "run":
        run_wall()
    else:
        report()


if __name__ == "__main__":
    main()
