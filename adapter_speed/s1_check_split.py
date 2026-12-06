"""S1 step 0: are the train prompts (fit_prompts) and the test items (benchmark eval rows) sentence-disjoint?

  venv/bin/python -W ignore adapter_speed/s1_check_split.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contextual_teacher as ct  # noqa: E402
import multitask_erase as mt  # noqa: E402


def input_key(row):
    return json.dumps(row["fields"], sort_keys=True) if "fields" in row else json.dumps(row.get("inputs"), sort_keys=True)


def main():
    train = [json.loads(line) for line in open(mt.FIT / "fit_prompts.jsonl")]
    test = ct.eval_rows()
    print("train prompts", len(train), "test items", len(test), "test tasks", Counter(r["task"] for r in test))
    print("test keys:", sorted(test[0].keys()))
    train_inputs = {(r["task"], input_key(r)) for r in train}
    train_texts = {json.dumps(v) for r in train for v in r["fields"].values()}
    exact = sum((r["task"], input_key(r)) in train_inputs for r in test)
    print("test items whose exact input also appears in train (same task):", exact, "/", len(test))
    if test and "fields" in test[0]:
        piece = sum(any(json.dumps(v) in train_texts for v in r["fields"].values()) for r in test)
        print("test items sharing any single field value with a train prompt:", piece, "/", len(test))
    print("train templates per task:", {t: sorted({r["template_id"] for r in train if r["task"] == t}) for t in sorted({r["task"] for r in train})})
    print("test templates (detect+compare):", Counter((r["task"], str(r["template_id"])) for r in test))


if __name__ == "__main__":
    main()
