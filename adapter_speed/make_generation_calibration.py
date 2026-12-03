"""Create a balanced, blinded 30-item human-calibration sheet from generation pilot v2.

Samples six outputs per task (two funny seed / four plain seed) across raw, wall, and set-value conditions.
Condition is omitted from the rating sheet; a private key maps opaque IDs back to task/source/condition.
The sheet is ready for human annotation; no human labels are fabricated here.
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE / "results" / "generation_pilot_v2.json"
RESPONSES = HERE / "results" / "generation_pilot_v2_responses.json"
OUT = HERE / "results" / "generation_calibration_30.json"
KEY = HERE / "results" / "generation_calibration_30_key.json"

CONDITIONS = ["raw", "wall_off_every_step", "set_funny_L20_every_step"]


def main():
    metadata = json.loads(PILOT.read_text())["metadata"]
    responses = json.loads(RESPONSES.read_text())
    sentences, labels = metadata["sentences"], metadata["labels"]
    chosen = []
    rng = random.Random(47)
    for task, task_outputs in responses.items():
        funny = [i for i, label in enumerate(labels) if label == 1]
        plain = [i for i, label in enumerate(labels) if label == 0]
        # Six per task: one funny and one plain source under each of the three conditions.
        funny_ids = rng.sample(funny, min(3, len(funny)))
        plain_ids = rng.sample(plain, min(3, len(plain)))
        selections = []
        for condition, funny_id, plain_id in zip(CONDITIONS, funny_ids, plain_ids):
            selections.extend([(funny_id, condition), (plain_id, condition)])
        for index, condition in selections:
            chosen.append({"task": task, "source": sentences[index],
                           "source_label": int(labels[index]), "condition": condition,
                           "response": task_outputs[condition][index]})
    rng.shuffle(chosen)
    key, sheet = [], []
    for i, item in enumerate(chosen, 1):
        rating_id = f"R{i:02d}"
        key.append({"rating_id": rating_id, "task": item["task"], "source_label": item["source_label"],
                    "condition": item["condition"], "source": item["source"]})
        sheet.append({"rating_id": rating_id, "task": item["task"], "source": item["source"],
                      "response": item["response"], "humor_0_to_4": "", "fluency_0_to_4": "",
                      "preservation_0_to_4": "", "notes": ""})
    OUT.write_text(json.dumps({"instructions": "Rate humor, fluency, and preservation from 0 (poor/absent) to 4 (excellent/strong). Judge the response itself, not the source label. For Create, preservation means relevance to the source topic, not copying.",
                               "ratings": sheet}, indent=2, ensure_ascii=False))
    KEY.write_text(json.dumps(key, indent=2, ensure_ascii=False))
    print(f"saved {len(sheet)} blind human-rating items to {OUT}; key at {KEY}")


if __name__ == "__main__":
    main()
