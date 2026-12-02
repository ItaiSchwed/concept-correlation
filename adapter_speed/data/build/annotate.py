"""Luna annotation of the external candidates (model-only annotation, stated in the dataset card).

  reddit   : clean + genuinely a setup/punchline joke + mechanism + funniness      -> produce
  nycc     : mechanism + exact trigger span of the caption + human explanation ok  -> explain
  semeval  : two senses + a short explanation of the pun, then a blind check       -> explain, locate
  unfun    : blind humorous/funniness verdict for both headlines of a pair         -> detect, compare, transform
  unfun2   : the same for the next 1,500 pairs (the first batch kept only 368 pairs that pass)

  venv/bin/python -u adapter_speed/data/build/annotate.py --stage reddit|nycc|semeval|unfun|all
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
import pools  # noqa: E402
from build_cards import AGENT, MECHANISMS, VERIFY_PROMPT  # noqa: E402
from text_utils import read_json, squash_tree, write_json  # noqa: E402
from data_gen import LUNA, ask_json, parallel  # noqa: E402

GEN = HERE / "gen"
WORKERS = int(os.environ.get("LUNA_WORKERS", "3"))  # more concurrent CLI calls made Luna answer "no response"
MECH = ", ".join(MECHANISMS)

REDDIT_PROMPT = f"""Annotate each joke candidate. For every item return {{"id": <id>, "clean": true|false, "joke": true|false, "mechanism": one of {MECH} or "none", "funniness": 0|1|2|3}}.
clean = false if it contains sexual content, slurs or hate, graphic violence, drug use, real tragedies, or targets a protected group. joke = true only if the
punchline is a deliberate comic payoff that fits the setup and the item is self-contained (not a factual riddle, not a list, not a meme reference needing outside context).
funniness = your strict rating of the item as a joke. Output a JSON list only, same order.
Items:
{{items}}"""

NYCC_PROMPT = f"""Each item is a New Yorker cartoon (scene description), a funny caption, and a human explanation of the humor. For every item return
{{"id": <id>, "clean": true|false, "mechanism": one of {MECH}, "trigger": "<the shortest exact span (1-6 words) copied from the CAPTION that carries the humor>", "explanation_ok": true|false}}.
clean = false if sexual, hateful or graphic. explanation_ok = true only if the human explanation correctly says why the caption is funny for this scene. Output a JSON list only, same order.
Items:
{{items}}"""

SEMEVAL_PROMPT = """Each item is a sentence containing a pun and its pun word. For every item return {"id": <id>, "sense_a": "<first meaning of the pun word, a few words>",
"sense_b": "<second meaning, a few words>", "explanation": "<one or two sentences: which two meanings the word has and how the sentence uses both>"}.
Output a JSON list only, same order.
Items:
{items}"""

SEMEVAL_CHECK = """Check each explanation of a pun. For every item return {"id": <id>, "explanation_correct": true|false}: true only if the explanation names two
genuinely different meanings of the pun word and the sentence plausibly supports both. Output a JSON list only, same order.
Items:
{items}"""


def run_batches(name, items, per_call, make_listing, prompt):
    """Annotate items in cached batches; returns {item index: Luna row} (rows lack the id)."""
    GEN.mkdir(exist_ok=True)
    chunks = [(i, items[i:i + per_call]) for i in range(0, len(items), per_call)]

    def run(job):
        start, chunk = job
        cache = GEN / f"annot_{name}_{start:05d}.json"
        if cache.exists():
            return read_json(cache)
        for _ in range(3):
            try:
                listing = "\n".join(make_listing(n, it) for n, it in enumerate(chunk))
                reply = ask_json(prompt.replace("{items}", listing), LUNA, agent=AGENT)
                if isinstance(reply, list) and len(reply) == len(chunk) and all(r.get("id") == n for n, r in enumerate(reply)):
                    rows = [squash_tree({k: v for k, v in r.items() if k != "id"}) for r in reply]
                    write_json(cache, rows)
                    print(f"{name} chunk {start} ok", flush=True)
                    return rows
            except Exception as error:  # noqa: BLE001
                print(f"{name} chunk {start} retry: {error}", flush=True)
        return [None] * len(chunk)

    out = {}
    for (start, chunk), rows in zip(chunks, parallel(run, chunks, workers=WORKERS)):
        for n, row in enumerate(rows):
            out[start + n] = row
    return out


def dump(name, items, rows):
    merged = [{**it, "annot": rows.get(i)} for i, it in enumerate(items)]
    write_json(GEN / f"annotated_{name}.json", merged)
    print(f"{name}: {sum(m['annot'] is not None for m in merged)} of {len(merged)} annotated")


def stage_reddit():
    items = pools.reddit_candidates()
    rows = run_batches("reddit", items, 40, lambda n, it: f'[{n}] setup: {json.dumps(it["setup"], ensure_ascii=False)} | punchline: {json.dumps(it["punchline"], ensure_ascii=False)}', REDDIT_PROMPT)
    dump("reddit", items, rows)


def stage_nycc():
    items = pools.nycc_candidates()
    rows = run_batches("nycc", items, 15, lambda n, it: f'[{n}] scene: {json.dumps(it["scene"], ensure_ascii=False)} | caption: {json.dumps(it["caption"], ensure_ascii=False)} | explanation: {json.dumps(it["explanation"], ensure_ascii=False)}', NYCC_PROMPT)
    dump("nycc", items, rows)


def stage_semeval():
    items = pools.semeval_puns()
    random.Random(2).shuffle(items)
    items = items[:700]
    rows = run_batches("semeval", items, 25, lambda n, it: f'[{n}] sentence: {json.dumps(it["text"], ensure_ascii=False)} | pun word: {json.dumps(it["pun_word"])}', SEMEVAL_PROMPT)
    ok = [(i, it) for i, it in enumerate(items) if rows.get(i)]
    check_items = [{**it, "explanation": rows[i]["explanation"]} for i, it in ok]
    checks = run_batches("semeval_check", check_items, 30, lambda n, it: f'[{n}] sentence: {json.dumps(it["text"], ensure_ascii=False)} | pun word: {json.dumps(it["pun_word"])} | explanation: {json.dumps(it["explanation"], ensure_ascii=False)}', SEMEVAL_CHECK)
    for pos, (i, _) in enumerate(ok):
        rows[i] = {**rows[i], "explanation_correct": (checks.get(pos) or {}).get("explanation_correct")}
    dump("semeval", items, rows)


def stage_unfun(name="unfun", lo=0, hi=1500):
    pairs = pools.unfun_pairs()
    random.Random(4).shuffle(pairs)
    pairs = pairs[lo:hi]
    texts = [(i, kind, p[kind]) for i, p in enumerate(pairs) for kind in ("funny", "plain")]
    random.Random(9).shuffle(texts)
    rows = run_batches(name, texts, 50, lambda n, t: f"[{n}] {json.dumps(t[2], ensure_ascii=False)}", VERIFY_PROMPT.format(mechs=MECH, items="{items}"))
    verdict = {}
    for k, (i, kind, _) in enumerate(texts):
        verdict.setdefault(i, {})[kind] = rows.get(k)
    dump(name, pairs, {i: verdict.get(i) for i in range(len(pairs))})


def stage_unfun2():
    stage_unfun("unfun2", 1500, 3000)


STAGES = {"reddit": stage_reddit, "nycc": stage_nycc, "semeval": stage_semeval, "unfun": stage_unfun, "unfun2": stage_unfun2}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=[*STAGES, "all"], required=True)
    args = parser.parse_args()
    for stage in (STAGES if args.stage == "all" else [args.stage]):
        STAGES[stage]()
