"""Luna judges 30 saved SmolLM3 replies per task (180 in total) against the benchmark gold.

For every reply Luna gets the task input, the benchmark gold and the model's answer and returns one score:
  1   = same as the gold (for produce: a different joke is fine if it follows the rules; for transform: different wording is fine
        if the goal is reached and the facts are kept)
  0.5 = almost the same but with a crucial miss (key information left out, or too broad / says too much)
  0   = not good
The report gives the mean per task (sum / 30), the distribution, the mean by source, and the scripted score of score.py for the same items.

  venv/bin/python -u adapter_speed/data/build/luna_judge.py --stage run|report
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
from annotate import run_batches  # noqa: E402
from schema import GOAL, MECH_LIST  # noqa: E402
from score import BANNED, _text_of, extract_json  # noqa: E402
from text_utils import read_json, write_json  # noqa: E402

DATA = HERE.parent / "multitask_v1"
BASELINE = HERE.parents[1] / "results" / "data_baseline_v1.json"
OUT = HERE.parents[1] / "results" / "data_luna_judge_v1.json"
TASKS = ["detect", "compare", "locate", "produce", "transform", "explain"]
PER_TASK, PER_CALL = 30, 10
SCALE = ('Score each model answer against the benchmark gold: 1 = same as the gold; 0.5 = almost the same but with a crucial miss; 0 = not good at all. '
         'Return {"id": <id>, "score": 1|0.5|0, "reason": "<at most 15 words>"} for every item. Output a JSON list only, same order.\n')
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


def listing(task):
    def line(n, rec):
        i, gold, mine = rec["item"]["inputs"], rec["item"]["gold"], rec["answer"]
        if task == "detect":
            return f'[{n}] text: {j(i["text"])} | gold: {j(gold["label"])} | model: {j(mine.get("label"))}'
        if task == "compare":
            return f'[{n}] A: {j(i["text_a"])} | B: {j(i["text_b"])} | gold: {j(gold["funnier"])} | model: {j(mine.get("funnier"))}'
        if task == "locate":
            return f'[{n}] text: {j(i["text"])} | gold span: {j(gold["span"])} | model span: {j(mine.get("span"))}'
        if task == "produce":
            meta = rec["item"]["meta"]
            return (f'[{n}] setup: {j(i["setup"])} | style: {j(meta["mechanism"])} | max_words: {meta["max_words"]} | banned words: joke, funny, hilarious, pun, humor, comedy, laugh | '
                    f'real joke punchline: {j(gold["text"])} | model punchline: {j(mine.get("text"))}')
        if task == "transform":
            return (f'[{n}] goal: {j(GOAL[i["direction"]])} | source: {j(i["text"])} | facts to keep: {j(rec["item"]["meta"]["keep_words"])} | '
                    f'reference rewrite: {j(gold["text"])} | model rewrite: {j(mine.get("text"))}')
        material = f'cartoon scene: {j(i["scene"])} caption: {j(i["caption"])}' if i.get("scene") else f'text: {j(i["text"])}'
        return f'[{n}] {material} | gold: {j(gold)} | model: {j({k: mine.get(k) for k in ("mechanism", "trigger", "explanation")})}'
    return line


def sample_records(task, baseline, items, rng):
    rows = baseline[task]["rows"]
    by_source = defaultdict(list)
    for r in rows:
        by_source[r["source"]].append(r)
    picked = []
    for group in by_source.values():
        picked += rng.sample(group, round(PER_TASK * len(group) / len(rows)))
    picked = picked[:PER_TASK] + rng.sample([r for r in rows if r not in picked], max(0, PER_TASK - len(picked)))
    out = []
    for r in picked:
        reply = extract_json(r["reply"])
        answer = {k: _text_of(reply, k) for k in ("label", "funnier", "span", "text", "mechanism", "trigger", "explanation")} if reply else {"raw_reply_not_valid_json": r["reply"][:400]}
        out.append({"id": r["id"], "source": r["source"], "item": items[task][r["id"]], "answer": answer, "script": r["score"]})
    return out


def stage_run():
    baseline = read_json(BASELINE)
    items = {t: {json.loads(line)["id"]: json.loads(line) for line in open(DATA / f"{t}.jsonl")} for t in TASKS}
    rng, results = random.Random(11), {}
    for task in TASKS:
        recs = sample_records(task, baseline, items, rng)
        rows = run_batches(f"lj_{task}", recs, PER_CALL, listing(task), RUBRIC[task] + "\n" + SCALE + "Items:\n{items}")
        results[task] = [{"id": r["id"], "source": r["source"], "gold": r["item"]["gold"], "model": r["answer"], "script_correct": r["script"]["correct"],
                          "luna_score": float((rows.get(i) or {}).get("score", -1)), "luna_reason": (rows.get(i) or {}).get("reason", "")} for i, r in enumerate(recs)]
        print(task, "done", flush=True)
    write_json(OUT, results)


def stage_report():
    results = read_json(OUT)
    print(f"{'task':10s} {'n':>3s} {'Luna mean':>10s}  {'#1':>3s} {'#0.5':>5s} {'#0':>3s}   {'scripted':>8s}")
    for task, recs in results.items():
        scores = [r["luna_score"] for r in recs]
        counts = Counter(scores)
        print(f"{task:10s} {len(recs):3d} {sum(scores) / len(recs):10.3f}  {counts[1.0]:3d} {counts[0.5]:5d} {counts[0.0]:3d}   {sum(r['script_correct'] for r in recs) / len(recs):8.3f}"
              + (f"   !! {counts[-1.0]} unscored" if counts[-1.0] else ""))
    print("\nmean Luna score by source:")
    for task, recs in results.items():
        by_source = defaultdict(list)
        for r in recs:
            by_source[r["source"]].append(r["luna_score"])
        print(f"  {task:10s}", {s: f"{sum(v) / len(v):.2f} (n={len(v)})" for s, v in by_source.items()})
    total = [r["luna_score"] for recs in results.values() for r in recs]
    print(f"\nall {len(total)} items: mean Luna score {sum(total) / len(total):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("run", "report"), required=True)
    {"run": stage_run, "report": stage_report}[parser.parse_args().stage]()
