"""Tables for the global-bank runs (global_run.py). Every condition on the same items.

detect  : accuracy and P(humorous | funny gold) / P(humorous | plain gold)
compare : accuracy; locate : scripted correctness; explain : mechanism accuracy and the rate of claiming a mechanism for funny / none items
transform, produce : Luna humor level 0-3 of the written text (transform by requested goal, produce by the instruction arm of the pair)

  venv/bin/python adapter_speed/global_report.py --group zero|switch [--estimator unit]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from global_run import HUMOR_CACHE, RESULTS, condition_list, runs_dir  # noqa: E402
from multitask_report import rate_humor, reply_field  # noqa: E402
from luna_judge import BENCHMARK  # noqa: E402
from text_utils import read_json, write_json  # noqa: E402


def gold_of(task, key):
    return {r["id"]: r["gold"][key] for r in map(json.loads, open(BENCHMARK / f"{task}.jsonl"))}


def metrics(run, gold):
    det = run["detect"]
    said = np.array([r["score"].get("answer") == "humorous" for r in det])
    funny = np.array([gold["detect"][r["id"]] == "humorous" for r in det])
    claims = [(reply_field(r, "mechanism") not in ("", "none"), gold["explain"][r["id"]] != "none") for r in run["explain"]]
    texts = {t: [(reply_field(r, "text"), r["meta"]) for r in run[t]] for t in ("transform", "produce")}
    levels = rate_humor([t for rows in texts.values() for t, _ in rows], HUMOR_CACHE)
    level = lambda task, field, value: np.mean([levels[t] for t, m in texts[task] if t and m[field] == value] or [np.nan])  # noqa: E731
    return {"detect_acc": np.mean([r["score"]["correct"] for r in det]), "p_h_funny": said[funny].mean(), "p_h_plain": said[~funny].mean(),
            "compare_acc": np.mean([r["score"]["correct"] for r in run["compare"]]), "locate_acc": np.mean([r["score"]["correct"] for r in run["locate"]]),
            "explain_mech": np.mean([r["score"]["correct"] for r in run["explain"]]),
            "claims_funny": np.mean([c for c, g in claims if g]), "claims_none": np.mean([c for c, g in claims if not g]),
            "transform_plain": level("transform", "direction", "to_plain"), "transform_funny": level("transform", "direction", "to_funny"),
            "produce_humor_arm": level("produce", "condition", "humor_instruction"), "produce_neutral_arm": level("produce", "condition", "neutral_instruction"),
            "valid": np.mean([r["score"]["json_ok"] for rows in run.values() for r in rows])}


def main(group, estimator):
    gold = {"detect": gold_of("detect", "label"), "explain": gold_of("explain", "mechanism")}
    cols = ["detect_acc", "p_h_funny", "p_h_plain", "compare_acc", "locate_acc", "explain_mech", "claims_funny", "claims_none", "transform_plain", "transform_funny",
            "produce_humor_arm", "produce_neutral_arm", "valid"]
    lines = ["condition | detect acc | P(H|funny) | P(H|plain) | compare acc | locate acc | explain mech | claims funny/none items | transform humor to_plain/to_funny | produce humor level: funny-instruction / plain-instruction | valid JSON",
             "---|---|---|---|---|---|---|---|---|---|---"]
    table = {}
    for name in condition_list(group):
        if not (runs_dir(estimator) / f"{name}.json").exists():
            continue
        m = metrics(read_json(runs_dir(estimator) / f"{name}.json"), gold)
        table[name] = {k: float(m[k]) for k in cols}
        lines.append(f"{name} | {m['detect_acc']:.3f} | {m['p_h_funny']:.2f} | {m['p_h_plain']:.2f} | {m['compare_acc']:.3f} | {m['locate_acc']:.3f} | {m['explain_mech']:.3f} | "
                     f"{m['claims_funny']:.2f}/{m['claims_none']:.2f} | {m['transform_plain']:.2f}/{m['transform_funny']:.2f} | {m['produce_humor_arm']:.2f}/{m['produce_neutral_arm']:.2f} | {m['valid']:.3f}")
    text = "\n".join(lines)
    print(text)
    (RESULTS / f"global_{estimator}_{group}_table.md").write_text(text + "\n")
    write_json(RESULTS / f"global_{estimator}_{group}_table.json", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="zero")
    parser.add_argument("--estimator", default="unit")
    args = parser.parse_args()
    main(args.group, args.estimator)
