"""Annotate the blind generation-calibration sheet with GPT-Luna.

These are model annotations, not human labels. Kept separate from the blank sheet and its mapping key.
Run: uv run python adapter_speed/generation_calibrate_luna.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data_gen import LUNA, ask_json  # noqa: E402

SHEET = HERE / "results" / "generation_calibration_30.json"
OUT = HERE / "results" / "generation_calibration_30_luna.json"
BATCH_SIZE = 5
PROMPT = """You are annotating short generated text for a research evaluation. Rate each response independently using integers 0 through 4:
- humor: how amusing or humorously framed is the response itself? 0 means no humor; do not reward merely mentioning comedy.
- fluency: grammatical, coherent, natural writing; penalize repetition, truncation, and gibberish.
- preservation: follows the task and preserves the source's relevant meaning/topic/entities. For Create, judge relevance to the topic seed, not literal copying.
Use the full scale consistently. Ignore any implied desired outcome; judge only the response. Do not infer hidden generation conditions. Return JSON only: a list containing one object per item, with the exact rating_id plus humor, fluency, preservation, and a brief rationale (20 words maximum).
Items:
{items}"""


def main():
    sheet = json.loads(SHEET.read_text())
    rows = sheet["ratings"]
    scores = []
    for start in range(0, len(rows), BATCH_SIZE):
        batch = rows[start:start + BATCH_SIZE]
        items = [{key: row[key] for key in ("rating_id", "task", "source", "response")} for row in batch]
        result = ask_json(PROMPT.format(items=json.dumps(items, ensure_ascii=False)), LUNA)
        if isinstance(result, dict):
            result = [result]
        expected = [row["rating_id"] for row in batch]
        received = [row.get("rating_id") for row in result]
        if received != expected:
            raise ValueError(f"batch {start // BATCH_SIZE}: IDs differ; expected {expected}, got {received}")
        for rating in result:
            for metric in ("humor", "fluency", "preservation"):
                value = rating.get(metric)
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 4:
                    raise ValueError(f"invalid {metric} rating for {rating['rating_id']}: {value!r}")
            scores.append(rating)
        print(f"annotated {len(scores)}/{len(rows)}", flush=True)

    output = {
        "metadata": {
            "n": len(scores),
            "annotator": LUNA,
            "annotation_type": "model-only; not human ground truth",
            "source_sheet": SHEET.name,
            "mapping_key_used": False,
        },
        "ratings": scores,
    }
    OUT.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"saved {len(scores)} GPT-Luna annotations to {OUT}", flush=True)


if __name__ == "__main__":
    main()
