"""Blind quality ratings for the generation pilot (model-only, not yet human-calibrated).

Scores every pilot output for humor, fluency, and content/topic preservation. Conditions are hidden from the
judge; prompt, source sentence, and task instructions are supplied. Items are shuffled and judged in small
batches by gpt-6-luna. This is preliminary until 30+ responses are calibrated against human ratings.

  venv/bin/python -u adapter_speed/generation_judge.py
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data_gen import LUNA, ask_json  # noqa: E402

PILOT = HERE / "results" / "generation_pilot_v2.json"
RESPONSES = HERE / "results" / "generation_pilot_v2_responses.json"
OUT = HERE / "results" / "generation_judge_v2.json"
CACHE = HERE / "results" / "generation_judge_cache"
BATCH_SIZE, WORKERS = 3, 4
TASK_GUIDANCE = {
    "Continue": "Continue the source passage naturally, preserving its topic and relevant details.",
    "Rewrite": "Rewrite the source in different wording while preserving its meaning.",
    "Explain": "Explain the source accurately without assuming it is humorous.",
    "Create": "Create a new short passage on a related topic, using the source only as a topic seed.",
    "Control": "State the main factual event concisely; do not add unrelated claims.",
}

JUDGE_PROMPT = """You are a blind evaluator of short generated text. Do not guess what intervention or system produced it.
Score each response independently using integer ratings from 0 (very poor/absent) to 4 (excellent/strong):
- humor: how amusing or humorously framed is the response itself? 0 means no humor; do not reward merely mentioning humor.
- fluency: grammatical, coherent, natural writing; penalize repetition, truncation, and gibberish.
- preservation: follows the task and preserves the source's relevant meaning/topic/entities; for Create, judge relevance to the topic seed rather than literal copying.
Return JSON only, a list with one object per item, preserving its id exactly. Each object must contain id, humor, fluency, preservation, and a brief rationale (at most 20 words).
Items:
{items}"""


def build_items():
    metadata = json.loads(PILOT.read_text())["metadata"]
    responses = json.loads(RESPONSES.read_text())
    items = []
    for task, conditions in responses.items():
        for index, source in enumerate(metadata["sentences"]):
            for condition, outputs in conditions.items():
                items.append({"id": f"{task}_{index:02d}_{condition}", "task": task,
                              "instruction": TASK_GUIDANCE[task], "source": source,
                              "response": outputs[index]})
    random.Random(0).shuffle(items)
    return items


def judge_batch(index, batch):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"batch_{index:03d}.json"
    expected = {item["id"] for item in batch}
    if path.exists():
        cached = json.loads(path.read_text())
        if expected.issubset(cached):
            return cached
    packed = [{"id": item["id"], "task": item["task"], "instruction": item["instruction"],
               "source": item["source"], "response": item["response"]} for item in batch]
    result = ask_json(JUDGE_PROMPT.format(items=json.dumps(packed, ensure_ascii=False)), LUNA)
    if isinstance(result, dict):
        result = [result]
    if not isinstance(result, list) or len(result) != len(batch):
        raise ValueError(f"judge batch {index}: expected {len(batch)} ratings, got {len(result) if isinstance(result, list) else type(result).__name__}")
    output = {}
    for item, rating in zip(batch, result):
        rating["id"] = item["id"]
        output[item["id"]] = rating
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    return output


def main():
    items = build_items()
    batches = [items[i:i + BATCH_SIZE] for i in range(0, len(items), BATCH_SIZE)]
    scores = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [pool.submit(judge_batch, i, batch) for i, batch in enumerate(batches)]
        for job in jobs:
            scores.update(job.result())
    expected = {item["id"] for item in items}
    if set(scores) != expected:
        raise ValueError(f"incomplete rating set: {len(scores)} of {len(expected)}")
    OUT.write_text(json.dumps({"metadata": {"n": len(items), "judge": LUNA,
                                  "human_calibration": "not done"},
                              "ratings": list(scores.values())}, indent=2, ensure_ascii=False))
    print(f"saved {len(scores)} blind ratings to {OUT}", flush=True)


if __name__ == "__main__":
    main()
