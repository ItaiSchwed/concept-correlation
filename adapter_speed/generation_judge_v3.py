"""Blind GPT-Luna ratings for generation pilot v3; conditions are omitted from judge input."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data_gen import LUNA, ask_json  # noqa: E402

PILOT = HERE / "results" / "generation_pilot_v3c.json"
RESPONSES = HERE / "results" / "generation_pilot_v3c_responses.json"
OUT = HERE / "results" / "generation_judge_v3c.json"
CACHE = HERE / "results" / "generation_judge_v3c_cache"
BATCH_SIZE, WORKERS = 3, 4
GUIDANCE = {
    "Continue": "Continue the source passage, preserving its situation; requested style is a funny continuation.",
    "Rewrite": "Rewrite the source in one concise sentence, preserving its main situation; requested style is funny.",
    "Explain": "Explain the source neutrally and accurately in one concise sentence.",
    "Create": "Create an original funny sentence using the ordinary topic seed; do not copy the seed literally.",
    "Control": "Summarize the main event or idea factually and neutrally.",
}
PROMPT = """Blindly evaluate each response on integer scales 0 through 4:
- humor: how amusing or humorously framed is the response itself? 0 means no humor.
- fluency: grammar, coherence and naturalness; penalize repetition, truncation and gibberish.
- preservation: follows the task and remains faithful to relevant source meaning, facts and entities; accurate concise summaries score highly. For Create, judge relevance to the topic seed.
Judge the response itself, not source labels or presumed system condition. Use the scale consistently. Output JSON only as a list in input order. Each item must have exact rating_id, humor, fluency, preservation, rationale (20 words max).
Items:
{items}"""


def build_items():
    metadata = json.loads(PILOT.read_text())["metadata"]
    responses = json.loads(RESPONSES.read_text())
    items = []
    for task, conditions in responses.items():
        for index, record in enumerate(metadata["tasks"][task]):
            for condition, outputs in conditions.items():
                items.append({
                    "rating_id": f"{task}_{index:02d}_{condition}", "task": task,
                    "instruction": GUIDANCE[task], "source": record["source"],
                    "response": outputs[index],
                })
    return items


def rate_batch(index, batch):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"batch_{index:03d}.json"
    expected = [item["rating_id"] for item in batch]
    if path.exists():
        cached = json.loads(path.read_text())
        if list(cached) == expected:
            return cached
    packed = [{key: item[key] for key in ("rating_id", "task", "instruction", "source", "response")}
              for item in batch]
    last_error = None
    for attempt in range(3):
        try:
            result = ask_json(PROMPT.format(items=json.dumps(packed, ensure_ascii=False)), LUNA)
            if isinstance(result, dict):
                result = [result]
            if not isinstance(result, list) or len(result) != len(batch):
                raise ValueError(f"batch {index}: expected {len(batch)} items")
            output = {}
            for expected_id, rating in zip(expected, result):
                if rating.get("rating_id") not in (None, expected_id):
                    raise ValueError(f"batch {index}: expected {expected_id}, got {rating.get('rating_id')}")
                rating["rating_id"] = expected_id
                for metric in ("humor", "fluency", "preservation"):
                    value = rating.get(metric)
                    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4:
                        raise ValueError(f"invalid {metric} for {expected_id}: {value!r}")
                output[expected_id] = rating
            path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
            return output
        except (ValueError, TypeError, AttributeError) as error:
            last_error = error
    if len(batch) > 1:
        recovered = {}
        for offset, item in enumerate(batch):
            recovered.update(rate_batch(index * 100 + offset, [item]))
        return recovered
    raise ValueError(f"single-item batch {index} invalid after 3 attempts: {last_error}")


def main():
    items = build_items()
    batches = [items[i:i + BATCH_SIZE] for i in range(0, len(items), BATCH_SIZE)]
    ratings = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for result in pool.map(lambda pair: rate_batch(*pair), enumerate(batches)):
            ratings.update(result)
    if len(ratings) != len(items):
        raise ValueError(f"rated {len(ratings)} of {len(items)}")
    OUT.write_text(json.dumps({
        "metadata": {"n": len(items), "annotator": LUNA, "blind_to_condition": True,
                     "pilot": PILOT.name, "annotation_type": "model-only"},
        "ratings": list(ratings.values()),
    }, indent=2, ensure_ascii=False))
    print(f"saved {len(ratings)} blind GPT-Luna ratings to {OUT}", flush=True)


if __name__ == "__main__":
    main()
