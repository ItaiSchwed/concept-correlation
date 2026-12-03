"""Blind GPT-Luna ratings for prompt-mode pilot; intervention and prompt mode hidden."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data_gen import LUNA, ask_json  # noqa: E402

PILOT = HERE / "results" / "generation_prompt_mode_pilot_v2.json"
RESPONSES = HERE / "results" / "generation_prompt_mode_responses_v2.json"
OUT = HERE / "results" / "generation_prompt_mode_judge_v2.json"
CACHE = HERE / "results" / "generation_prompt_mode_judge_v2_cache"
BATCH_SIZE, WORKERS = 3, 4
PROMPT = """Rate each response independently with integer scores 0–4:
- humor: amusement/humorous framing in the response itself; 0 means no humor.
- fluency: grammar, coherence, naturalness; penalize repetition, truncation and gibberish.
- preservation: follows the task and remains faithful to source meaning/facts/entities; accurate summaries score highly. For Create, judge relevance to the topic seed.
Judge response quality without guessing hidden prompt mode or intervention. Return JSON list in input order; each item: exact rating_id, humor, fluency, preservation, rationale (20 words max).
Items:
{items}"""


def build_items():
    metadata = json.loads(PILOT.read_text())["metadata"]
    responses = json.loads(RESPONSES.read_text())
    items = []
    for task, modes in responses.items():
        for mode, conditions in modes.items():
            for condition, outputs in conditions.items():
                for index, response in enumerate(outputs):
                    items.append({
                        "rating_id": f"{task}_{mode}_{index:02d}_{condition}",
                        "task": task, "source": metadata["tasks"][task][index]["source"],
                        "response": response,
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
    packed = [{key: item[key] for key in ("rating_id", "task", "source", "response")} for item in batch]
    error = None
    for _ in range(3):
        try:
            result = ask_json(PROMPT.format(items=json.dumps(packed, ensure_ascii=False)), LUNA)
            if isinstance(result, dict):
                result = [result]
            if not isinstance(result, list) or len(result) != len(batch):
                raise ValueError("wrong number of results")
            output = {}
            for expected_id, rating in zip(expected, result):
                if rating.get("rating_id") not in (None, expected_id):
                    raise ValueError(f"wrong ID for {expected_id}")
                rating["rating_id"] = expected_id
                for metric in ("humor", "fluency", "preservation"):
                    value = rating.get(metric)
                    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4:
                        raise ValueError(f"invalid {metric} for {expected_id}: {value!r}")
                output[expected_id] = rating
            path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
            return output
        except (ValueError, TypeError, AttributeError) as exc:
            error = exc
    if len(batch) > 1:
        recovered = {}
        for offset, item in enumerate(batch):
            recovered.update(rate_batch(index * 100 + offset, [item]))
        return recovered
    raise ValueError(f"batch {index} invalid after retries: {error}")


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
        "metadata": {"n": len(items), "annotator": LUNA, "blind_to_prompt_mode": True,
                     "blind_to_condition": True, "annotation_type": "model-only"},
        "ratings": list(ratings.values()),
    }, indent=2, ensure_ascii=False))
    print(f"saved {len(ratings)} blind Luna ratings to {OUT}", flush=True)


if __name__ == "__main__":
    main()
