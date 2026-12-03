"""Tables for the multi-task erasure runs, every number paired against the raw model on the same items.

detect, compare : scripted accuracy (matched the Luna judge on 60/60 items), detect also P(humorous | funny) - P(humorous | plain)
locate, transform, explain : Luna judge score (1 / 0.5 / 0) through luna_judge.py, one tag per condition ("mt_<condition>")
all tasks : share of valid JSON replies; deltas carry 95% paired bootstrap intervals over items

  venv/bin/python -u adapter_speed/multitask_report.py --stage judge|table [--group zeroing]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data" / "build"))
import luna_judge  # noqa: E402
from multitask_erase import EVAL_IDS, RUNS, condition_list  # noqa: E402
from text_utils import read_json, write_json  # noqa: E402

JUDGED = ["locate", "transform", "explain"]
OUT = HERE / "results"


def run_path(name):
    return RUNS / f"{name.replace(':', '_')}.json"


def present(group):
    return [n for n in condition_list(group) if run_path(n).exists()]


def stage_judge(group):
    for name in present(group):
        run = read_json(run_path(name))
        replies = {task: {row["id"]: row["reply"] for row in run[task]} for task in JUDGED}
        luna_judge.judge_replies(replies, f"mt_{name}", ids_file=EVAL_IDS)


def paired(values, base, seed=0, n_boot=2000):
    """mean, delta against base, 95% bootstrap interval of the delta (same items, same order)."""
    values, base = np.asarray(values, float), np.asarray(base, float)
    diff = values - base
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(1)
    return values.mean(), diff.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def per_item(name):
    """{task: {id: number}} for the headline metric of each task under one condition."""
    run, out = read_json(run_path(name)), {}
    for task in ("detect", "compare"):
        out[task] = {row["id"]: float(row["score"]["correct"]) for row in run[task]}
    for task, scores in luna_judge.load_scores(f"mt_{name}", EVAL_IDS).items():
        out[task] = scores
    out["valid"] = {f'{t}:{row["id"]}': float(row["score"]["json_ok"]) for t, rows in run.items() for row in rows}
    return out


def humorous_gap(name):
    rows = read_json(run_path(name))["detect"]
    gold = {json_row["id"]: json_row["gold"]["label"] for json_row in map(__import__("json").loads, open(luna_judge.BENCHMARK / "detect.jsonl"))}
    rate = lambda label: np.mean([row["score"].get("answer") == "humorous" for row in rows if gold[row["id"]] == label])  # noqa: E731
    return rate("humorous"), rate("not_humorous")


def stage_table(group):
    names = present(group)
    base = per_item("raw")
    lines = ["condition | detect acc | compare acc | locate (Luna) | transform (Luna) | explain (Luna) | valid JSON | detect P(H|funny)/P(H|plain)",
             "---|---|---|---|---|---|---|---"]
    table = {}
    for name in names:
        cur, cells = per_item(name), []
        for task in ("detect", "compare", "locate", "transform", "explain"):
            ids = sorted(base[task])
            mean, delta, lo, hi = paired([cur[task][i] for i in ids], [base[task][i] for i in ids])
            cells.append(f"{mean:.3f}" if name == "raw" else f"{mean:.3f} ({delta:+.3f} [{lo:+.2f},{hi:+.2f}])")
            table.setdefault(name, {})[task] = {"mean": mean, "delta": delta, "ci": [lo, hi], "n": len(ids)}
        valid = np.mean(list(cur["valid"].values()))
        funny, plain = humorous_gap(name)
        lines.append(" | ".join([name] + cells + [f"{valid:.3f}", f"{funny:.2f}/{plain:.2f}"]))
        table[name]["valid_json"], table[name]["p_humorous"] = valid, [funny, plain]
    text = "\n".join(lines)
    print(text)
    (OUT / f"multitask_{group}_table.md").write_text(text + "\n")
    write_json(OUT / f"multitask_{group}_table.json", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("judge", "table"), required=True)
    parser.add_argument("--group", default="zeroing")
    args = parser.parse_args()
    {"judge": stage_judge, "table": stage_table}[args.stage](args.group)
