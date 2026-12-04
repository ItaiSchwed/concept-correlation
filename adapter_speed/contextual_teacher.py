"""Step 9, stage T: the dense per-(task, template) teacher on the multi-task benchmark (all 36 layers, same bank design as Finding 30).

  venv/bin/python -u adapter_speed/contextual_teacher.py --stage fit|calibrate|run
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import multitask_erase as mt  # noqa: E402
from multitask_prompts import anatomy  # noqa: E402
from score import score  # noqa: E402
from text_utils import write_json  # noqa: E402

DENSE = list(range(35, -1, -1))
MAPS, CALIB = mt.ART / "contextual_teacher_maps.pt", mt.ART / "contextual_teacher_calib.pt"
RUNS = mt.RESULTS / "contextual_runs"
EVAL_TASKS = ("detect", "compare")
CONDITIONS = {  # name -> (kind, target_p); None = erase
    "teacher_erase": ("real", None), "teacher_ctl": ("control", None),
    "teacher_p01": ("real", 0.01), "teacher_p99": ("real", 0.99),
    "teacher_swctl_p01": ("control", 0.01), "teacher_swctl_p99": ("control", 0.99),
}


def eval_rows():
    return [r for r in mt.eval_rows() if r["task"] in EVAL_TASKS]


def run_conditions(model, tok, rows, spans, make, names, prefix_path):
    """Generate under each named condition (skip finished files); make(name) returns an installed adapter or None."""
    RUNS.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = RUNS / f"{prefix_path}{name}.json"
        if path.exists():
            continue
        adapter = make(name)
        replies = mt.generate_rows(model, tok, rows, spans, adapter)
        if adapter is not None:
            adapter.remove()
        by_task = defaultdict(list)
        for r in rows:
            by_task[r["task"]].append({**replies[r["id"]], "score": score(r, replies[r["id"]]["reply"])})
        write_json(path, by_task)
        print(name, {t: round(sum(x["score"]["correct"] for x in v) / len(v), 3) for t, v in by_task.items()}, flush=True)


def stage_run():
    mt.seed_all()
    blob = torch.load(MAPS, weights_only=False)
    layout, maps = mt.load_layout(blob), blob["maps"]
    calibration = torch.load(CALIB, weights_only=False)
    model, tok = mt.load_model("left", mt.FP32)
    rows = eval_rows()
    spans = anatomy(tok, rows)

    def make(name):
        kind, target = CONDITIONS[name]
        return mt.make_adapter(maps, layout, DENSE, kind, model, target, calibration)
    run_conditions(model, tok, rows, spans, make, list(CONDITIONS), "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("fit", "calibrate", "run"), required=True)
    args = parser.parse_args()
    if args.stage == "fit":
        mt.stage_fit(10 ** 9, DENSE, MAPS)
    elif args.stage == "calibrate":
        mt.stage_calibrate(DENSE, MAPS, CALIB)
    else:
        stage_run()
