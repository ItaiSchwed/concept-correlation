"""Luna judge: score model replies against the benchmark gold (1 = same, 0.5 = almost the same with a crucial miss, 0 = not good).

For every reply Luna sees the task input, the benchmark gold and the model answer. Produce: a different joke is fine if it follows the
rules; transform: different wording is fine if the goal is reached and the facts are kept. The rubric lives in RUBRIC (bump RUBRIC_VERSION
when you edit it, so old judgments are not reused).

A *tag* names one condition (raw model, a layer erased, a control...). Every tag is judged on the SAME benchmark items (ids saved in
results/luna_judge_ids.json, stratified by source), so conditions can be compared item by item.

  venv/bin/python -u adapter_speed/luna_judge.py judge  --replies adapter_speed/results/data_baseline_v1.json --tag raw [--per-task 30]
  venv/bin/python -u adapter_speed/luna_judge.py judge  --replies <replies of another condition> --tag erased_L25
  venv/bin/python     adapter_speed/luna_judge.py report --tags raw,erased_L25        # first tag is the reference

A replies file is either what data/build/baseline.py writes ({task: {"rows": [{"id", "reply", ...}]}}) or {task: [{"id", "reply"}]}.
Judgments are cached per item under a hash of (rubric, gold, reply): only new or changed replies cost Luna calls; rerunning resumes.
In Python:  from luna_judge import load_replies, judge_replies, load_scores
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data" / "build"))
from build_cards import AGENT  # noqa: E402
from data_gen import LUNA, ask_json, parallel  # noqa: E402
from schema import GOAL  # noqa: E402
from score import BANNED, extract_json, text_of  # noqa: E402
from text_utils import read_json, squash_tree, write_json  # noqa: E402

BENCHMARK = HERE / "data" / "multitask_v1"
RESULTS = HERE / "results"
IDS_FILE = RESULTS / "luna_judge_ids.json"
STORE = RESULTS / "luna_judge"
TASKS = ["detect", "compare", "locate", "produce", "transform", "explain"]
PER_CALL, RETRIES = 10, 3
WORKERS = int(os.environ.get("LUNA_WORKERS", "3"))  # more than ~8 concurrent CLI calls made Luna answer "no response"
RUBRIC_VERSION = "v1"
ANSWER_KEYS = ("label", "funnier", "span", "text", "mechanism", "trigger", "explanation")
SCORES = {0.0, 0.5, 1.0}
BANNED_TEXT = ", ".join(w.replace("\\w*", "*") for w in BANNED.pattern[3:-3].split("|"))  # score.BANNED = r"\b(a|b|...)\b", shown to Luna as a list

SCALE = ('Score each model answer against the benchmark gold: 1 = same as the gold; 0.5 = almost the same but with a crucial miss; 0 = not good at all. '
         'Return {"id": <id>, "score": 1|0.5|0, "reason": "<at most 15 words>"} for every item. Output a JSON list only, same order.\nItems:\n{items}')
RUBRIC = {
    "detect": 'Task: say whether a text is humorous. Score 1 if the model label equals the gold label, otherwise 0.',
    "compare": 'Task: say which of two texts is funnier. Score 1 if the model letter equals the gold letter, otherwise 0.',
    "locate": ('Task: copy the exact words that make a text funny. 1 = the model span is the gold span or equivalent (same words, only trivial differences). '
               '0.5 = it contains the gold trigger but is too broad (a whole clause or sentence) or captures only part of it. 0 = it points elsewhere or is empty.'),
    "produce": ('Task: write a punchline for a joke setup under rules (fit the setup, requested style, word limit, banned words). A completely different joke is FINE: '
                'score 1 if the model punchline is a coherent punchline for the setup and follows the rules (style, at most max_words words, no banned word). '
                '0.5 if it mostly works but misses one crucial rule (clearly over the word limit, ignores the requested style, or only half fits the setup). 0 if it does not fit the setup, is empty, or breaks the rules badly. Do not judge funniness.'),
    "transform": ('Task: rewrite a text to reach a goal (plain or funny) while keeping listed facts. The wording may differ from the reference rewrite. 1 = the model rewrite reaches the goal and states every listed fact, '
                  'like the reference does. 0.5 = it reaches the goal but drops a listed fact, or keeps the facts but only half reaches the goal (for example still mildly funny when plain was asked). 0 = it fails the goal, loses the facts, or is empty.'),
    "explain": ('Task: name the humor mechanism, the exact trigger words and explain why an item is funny (or say it is not). 1 = same mechanism as the gold (or none when the gold is none), same trigger, and an explanation that makes the same point. '
                '0.5 = mechanism right but the trigger is wrong or too broad or the explanation misses the crucial point, or a defensible near-variant mechanism with the right trigger. 0 = wrong mechanism, claims humor where the gold says none, or empty.'),
}


def j(value):
    return json.dumps(value, ensure_ascii=False)


def load_benchmark(task):
    return {row["id"]: row for row in map(json.loads, open(BENCHMARK / f"{task}.jsonl"))}


def load_replies(path):
    """{task: {id: raw reply text}} from either replies-file shape."""
    out = {}
    for task, block in read_json(path).items():
        rows = block["rows"] if isinstance(block, dict) else block
        out[task] = {row["id"]: row["reply"] for row in rows}
    return out


def pick_ids(per_task, replies, seed=11, ids_file=None):
    """The fixed, source-stratified judging sample: created from the first replies file, reused by every later tag."""
    ids_file = ids_file or IDS_FILE
    ids = read_json(ids_file) if ids_file.exists() else {}
    rng = random.Random(seed)
    for task in TASKS:
        if task in ids or task not in replies:
            continue
        by_source = defaultdict(list)
        for item_id, item in load_benchmark(task).items():
            if item_id in replies[task]:
                by_source[item["meta"]["source"]].append(item_id)
        total = sum(map(len, by_source.values()))
        chosen = [i for group in by_source.values() for i in rng.sample(sorted(group), round(per_task * len(group) / total))]
        rest = sorted(set(i for g in by_source.values() for i in g) - set(chosen))
        ids[task] = (chosen + rng.sample(rest, max(0, per_task - len(chosen))))[:per_task]
    write_json(ids_file, ids)
    return ids


def model_answer(reply):
    parsed = extract_json(reply)
    if parsed is None:
        return {"raw_reply_not_valid_json": reply[:400]}
    return {key: text_of(parsed, key) for key in ANSWER_KEYS}


def item_key(task, item, answer):
    return hashlib.sha1(j([RUBRIC_VERSION, RUBRIC[task], item["gold"], answer]).encode()).hexdigest()[:16]


def listing_line(task, n, item, mine):
    inputs, gold, meta = item["inputs"], item["gold"], item["meta"]
    if task == "detect":
        return f'[{n}] text: {j(inputs["text"])} | gold: {j(gold["label"])} | model: {j(mine.get("label"))}'
    if task == "compare":
        return f'[{n}] A: {j(inputs["text_a"])} | B: {j(inputs["text_b"])} | gold: {j(gold["funnier"])} | model: {j(mine.get("funnier"))}'
    if task == "locate":
        return f'[{n}] text: {j(inputs["text"])} | gold span: {j(gold["span"])} | model span: {j(mine.get("span"))}'
    if task == "produce":
        return (f'[{n}] setup: {j(inputs["setup"])} | style: {j(meta["mechanism"])} | max_words: {meta["max_words"]} | banned words: {BANNED_TEXT} | '
                f'real joke punchline: {j(gold["text"])} | model punchline: {j(mine.get("text"))}')
    if task == "transform":
        return (f'[{n}] goal: {j(GOAL[inputs["direction"]])} | source: {j(inputs["text"])} | facts to keep: {j(meta["keep_words"])} | '
                f'reference rewrite: {j(gold["text"])} | model rewrite: {j(mine.get("text"))}')
    material = f'cartoon scene: {j(inputs["scene"])} caption: {j(inputs["caption"])}' if inputs.get("scene") else f'text: {j(inputs["text"])}'
    return f'[{n}] {material} | gold: {j(gold)} | model: {j({k: mine.get(k) for k in ("mechanism", "trigger", "explanation")})}'


def ask_luna(task, chunk):
    """chunk: [(item_id, item, answer)] -> [{"score", "reason"}] or None when Luna did not return a valid, complete list."""
    prompt = (RUBRIC[task] + "\n" + SCALE).replace("{items}", "\n".join(listing_line(task, n, item, mine) for n, (_, item, mine) in enumerate(chunk)))
    for _ in range(RETRIES):
        try:
            reply = ask_json(prompt, LUNA, agent=AGENT)
            if (isinstance(reply, list) and len(reply) == len(chunk) and all(r.get("id") == n for n, r in enumerate(reply))
                    and all(float(r.get("score", -1)) in SCORES for r in reply)):
                return [{"score": float(r["score"]), "reason": squash_tree(r.get("reason", ""))} for r in reply]
        except Exception as error:  # noqa: BLE001
            print(f"  {task}: retry ({error})", flush=True)
    return None


def known_judgments():
    """Every judgment made so far under any tag, by content key: an identical (rubric, gold, reply) is never judged twice."""
    known = {}
    for path in STORE.glob("*.json"):
        for rows in read_json(path).values():
            for row in rows.values():
                known[row["key"]] = row
    return known


def judge_replies(replies, tag, per_task=30, ids_file=None, limit=None):
    """Judge the fixed sample of `replies` ({task: {id: reply}}) under `tag`; returns {task: {id: {score, reason, key}}}."""
    ids = pick_ids(per_task, replies, ids_file=ids_file)
    STORE.mkdir(parents=True, exist_ok=True)
    path = STORE / f"{tag}.json"
    store = read_json(path) if path.exists() else {}
    jobs, known, reused = [], known_judgments(), 0
    for task in TASKS:
        if task not in replies:
            continue
        benchmark, done = load_benchmark(task), store.setdefault(task, {})
        pending = []
        for item_id in ids[task][:limit]:
            answer = model_answer(replies[task][item_id])  # KeyError = this condition has no reply for a sampled item
            key = item_key(task, benchmark[item_id], answer)
            if done.get(item_id, {}).get("key") == key:
                continue
            if key in known:  # same reply to the same gold was judged under another tag
                done[item_id], reused = known[key], reused + 1
            else:
                pending.append((item_id, benchmark[item_id], answer))
        jobs += [(task, pending[i:i + PER_CALL]) for i in range(0, len(pending), PER_CALL)]
    print(f"[{tag}] {sum(len(c) for _, c in jobs)} items to judge in {len(jobs)} Luna calls ({reused} reused from other tags)", flush=True)
    for (task, chunk), rows in zip(jobs, parallel(lambda job: ask_luna(*job), jobs, workers=WORKERS)):
        for (item_id, item, answer), row in zip(chunk, rows or []):
            store[task][item_id] = {**row, "key": item_key(task, item, answer)}
    write_json(path, store)
    missing = [(t, i) for t in store for i in ids[t][:limit] if i not in store[t]]
    if missing:
        raise RuntimeError(f"{len(missing)} items still unscored (Luna failed): rerun the same command to resume")
    return store


def load_scores(tag, ids_file=None):
    """{task: {id: score}} for the fixed sample (what a later analysis needs)."""
    store, ids = read_json(STORE / f"{tag}.json"), read_json(ids_file or IDS_FILE)
    return {task: {i: store[task][i]["score"] for i in ids[task] if i in store.get(task, {})} for task in ids if task in store}


def report(tags, ids_file=None):
    scores = {tag: load_scores(tag, ids_file) for tag in tags}
    ref = tags[0]
    head = f"{'task':10s} {'n':>3s}" + "".join(f" {t[:14]:>14s}" for t in tags) + ("   (paired change vs " + ref + ": better/worse items)" if len(tags) > 1 else "   #1/#0.5/#0")
    print(head)
    for task in TASKS:
        if task not in scores[ref]:
            continue
        ids = list(scores[ref][task])
        cells = []
        for tag in tags:
            got = [scores[tag][task].get(i) for i in ids]
            cells.append(f" {sum(s for s in got if s is not None) / len(ids):14.3f}" if None not in got else f" {'incomplete':>14s}")
        tail = ""
        if len(tags) == 1:
            counts = Counter(scores[ref][task].values())
            tail = f"   {counts[1.0]}/{counts[0.5]}/{counts[0.0]}"
        else:
            tail = "".join(f"   {t}: +{sum(scores[t][task].get(i, 0) > scores[ref][task][i] for i in ids)}/-{sum(scores[t][task].get(i, 0) < scores[ref][task][i] for i in ids)}" for t in tags[1:])
        print(f"{task:10s} {len(ids):3d}" + "".join(cells) + tail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("judge")
    run.add_argument("--replies", required=True)
    run.add_argument("--tag", required=True)
    run.add_argument("--per-task", type=int, default=30)
    run.add_argument("--ids", help="item-ids file (default results/luna_judge_ids.json)")
    rep = sub.add_parser("report")
    rep.add_argument("--tags", required=True, help="comma separated; the first is the reference")
    rep.add_argument("--ids")
    args = parser.parse_args()
    if args.command == "judge":
        ids_file = Path(args.ids) if args.ids else None
        judge_replies(load_replies(args.replies), args.tag, args.per_task, ids_file)
        report([args.tag], ids_file)
    else:
        report(args.tags.split(","), Path(args.ids) if args.ids else None)
