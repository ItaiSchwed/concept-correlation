"""Audit the assembled benchmark: structure, balance, duplicates and shortcuts. Writes multitask_v1/report.json.

  venv/bin/python adapter_speed/data/build/audit.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from inspect_external import shortcut_auc  # noqa: E402
from score import GOLD_KEYS  # noqa: E402

DATA = HERE.parent / "multitask_v1"
TASKS = ["detect", "compare", "locate", "produce", "transform", "explain"]
PLACEHOLDER = re.compile(r"\{(text|text_a|text_b|setup|style|max_words|goal|keep|material|format)\}")


def load(task):
    return [json.loads(line) for line in open(DATA / f"{task}.jsonl")]


def upper_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(c.isupper() for c in letters) / max(1, len(letters))


def structure(task, items):
    problems = []
    for it in items:
        if set(it["gold"]) != set(GOLD_KEYS[task]):
            problems.append(f"{it['id']}: gold keys {sorted(it['gold'])}")
        if PLACEHOLDER.search(it["prompt"]) or '"reasoning"' not in it["prompt"]:
            problems.append(f"{it['id']}: prompt not fully rendered")
        if not all(isinstance(v, str) for v in it["gold"].values()):
            problems.append(f"{it['id']}: non-string gold")
    texts = [json.dumps(it["inputs"], sort_keys=True) for it in items]
    return {"problems": problems[:10], "n_problems": len(problems), "duplicate_inputs": len(texts) - len(set(texts))}


def balance(items):
    return {"source": dict(Counter(i["meta"]["source"] for i in items)), "template": dict(sorted(Counter(i["template_id"] for i in items).items())),
            "split": dict(Counter(i["meta"]["split"] for i in items)), "gold": dict(Counter(json.dumps(i["gold"], sort_keys=True) for i in items).most_common(0))}


def detect_shortcuts(items):
    out = {}
    for name, subset in [("all", items)] + [(s, [i for i in items if i["meta"]["source"] == s]) for s in sorted({i["meta"]["source"] for i in items})]:
        texts = [i["inputs"]["text"] for i in subset]
        labels = [int(i["gold"]["label"] == "humorous") for i in subset]
        groups = [hash(i["meta"]["group"]) % 10**9 for i in subset]
        bow, length = shortcut_auc(texts, labels, groups)
        case_x = np.array([[upper_share(t)] for t in texts])
        case = roc_auc_score(labels, LogisticRegression().fit(case_x, labels).predict_proba(case_x)[:, 1])
        out[name] = {"n": len(subset), "humorous_share": round(float(np.mean(labels)), 3), "bow_auc": bow, "length_auc": length, "case_auc": round(float(case), 3)}
    return out


def main():
    report = {}
    for task in TASKS:
        items = load(task)
        report[task] = {"n": len(items), **structure(task, items), **balance(items)}
        if task == "detect":
            report[task]["shortcuts"] = detect_shortcuts(items)
        if task == "compare":
            a = [i["gold"]["funnier"] == "A" for i in items]
            diff = np.array([[len(i["inputs"]["text_a"].split()) - len(i["inputs"]["text_b"].split())] for i in items])
            report[task]["a_share"] = round(float(np.mean(a)), 3)
            report[task]["length_difference_auc"] = round(float(roc_auc_score(a, LogisticRegression().fit(diff, a).predict_proba(diff)[:, 1])), 3)
            report[task]["difficulty"] = dict(Counter(i["meta"].get("difficulty") for i in items))
        if task == "locate":
            report[task]["span_in_text"] = float(np.mean([i["gold"]["span"].lower() in i["inputs"]["text"].lower() for i in items]))
            report[task]["span_is_last_word"] = float(np.mean([i["inputs"]["text"].lower().rstrip(' .!?"\'').endswith(i["gold"]["span"].lower()) for i in items]))
            report[task]["span_words"] = dict(Counter(len(i["gold"]["span"].split()) for i in items))
        if task == "produce":
            report[task]["mechanism"] = dict(Counter(i["meta"]["mechanism"] for i in items))
            report[task]["gold_words_median"] = int(np.median([len(i["gold"]["text"].split()) for i in items]))
        if task == "transform":
            report[task]["direction"] = dict(Counter(i["meta"]["direction"] for i in items))
            ratio = [len(i["gold"]["text"].split()) / max(1, len(i["inputs"]["text"].split())) for i in items]
            report[task]["reference_length_ratio_quartiles"] = [round(float(q), 2) for q in np.percentile(ratio, [25, 50, 75])]
        if task == "explain":
            report[task]["mechanism"] = dict(Counter(i["gold"]["mechanism"] for i in items))
            report[task]["none_share"] = round(float(np.mean([i["gold"]["mechanism"] == "none" for i in items])), 3)
        print(task, json.dumps({k: v for k, v in report[task].items() if k != "problems"}, ensure_ascii=False)[:900], flush=True)
    (DATA / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
