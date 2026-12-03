"""Tables for the multi-task erasure runs, every number paired against the raw model on the same items.

detect, compare : scripted accuracy (matched the Luna judge on 60/60 items), detect also P(humorous | funny) - P(humorous | plain)
locate, transform, explain : Luna judge score (1 / 0.5 / 0) through luna_judge.py, one tag per condition ("mt_<condition>")
all tasks : share of valid JSON replies; deltas carry 95% paired bootstrap intervals over items

  venv/bin/python -u adapter_speed/multitask_report.py --stage judge|table [--group zeroing]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import matthews_corrcoef

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data" / "build"))
import luna_judge  # noqa: E402
from data_gen import LUNA, ask_json, parallel  # noqa: E402
from multitask_erase import EVAL_IDS, RUNS, condition_list  # noqa: E402
from score import extract_json, text_of  # noqa: E402
from text_utils import read_json, write_json  # noqa: E402

HUMOR_N = 30  # transform outputs rated by Luna per switching condition
JUDGED = ["locate", "transform"]  # explain is scripted (mechanism match, claims-humor rate): its raw Luna score is 0.17, no headroom
OUT = HERE / "results"


def run_path(name):
    return RUNS / f"{name.replace(':', '_')}.json"


def present(group):
    return [n for n in condition_list(group) if run_path(n).exists()]


def stage_judge(group, limit=None):
    if group == "switch":  # the switching tables use scripted metrics and humor ratings; the gold span does not depend on the setting
        return
    for name in present(group):
        run = read_json(run_path(name))
        replies = {task: {row["id"]: row["reply"] for row in run[task]} for task in JUDGED}
        luna_judge.judge_replies(replies, f"mt_{name}", ids_file=EVAL_IDS, limit=limit)


def paired(values, base, seed=0, n_boot=2000):
    """mean, delta against base, 95% bootstrap interval of the delta (same items, same order)."""
    values, base = np.asarray(values, float), np.asarray(base, float)
    diff = values - base
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(1)
    return values.mean(), diff.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def per_item(name):
    """{task: {id: number}} for the headline metric of each task under one condition."""
    run, out = read_json(run_path(name)), {}
    for task in ("detect", "compare", "explain"):
        out[task] = {row["id"]: float(row["score"]["correct"]) for row in run[task]}
    for task, scores in luna_judge.load_scores(f"mt_{name}", EVAL_IDS).items():
        out[task] = scores
    out["valid"] = {f'{t}:{row["id"]}': float(row["score"]["json_ok"]) for t, rows in run.items() for row in rows}
    return out


def humorous_gap(name):
    rows = read_json(run_path(name))["detect"]
    gold = {json_row["id"]: json_row["gold"]["label"] for json_row in map(__import__("json").loads, open(luna_judge.BENCHMARK / "detect.jsonl"))}
    rate = lambda label: np.mean([row["score"].get("answer") == "humorous" for row in rows if gold[row["id"]] == label])  # noqa: E731
    return rate("humorous"), rate("not_humorous")


def stage_table(group):
    names = [n for n in present(group) if n == "raw" or (luna_judge.STORE / f"mt_{n}.json").exists()]  # a run finished after the last judging is skipped, not fatal
    base = per_item("raw")
    lines = ["condition | detect acc | compare acc | locate (Luna) | transform (Luna) | explain mechanism acc | valid JSON | detect P(H|funny)/P(H|plain)",
             "---|---|---|---|---|---|---|---"]
    table = {}
    for name in names:
        cur, cells = per_item(name), []
        for task in ("detect", "compare", "locate", "transform", "explain"):
            ids = sorted(set(base[task]) & set(cur[task]))  # items judged under both conditions
            mean, delta, lo, hi = paired([cur[task][i] for i in ids], [base[task][i] for i in ids])
            cells.append(f"{mean:.3f}" if name == "raw" else f"{mean:.3f} ({delta:+.3f} [{lo:+.2f},{hi:+.2f}])")
            table.setdefault(name, {})[task] = {"mean": mean, "delta": delta, "ci": [lo, hi], "n": len(ids)}
        valid = np.mean(list(cur["valid"].values()))
        funny, plain = humorous_gap(name)
        lines.append(" | ".join([name] + cells + [f"{valid:.3f}", f"{funny:.2f}/{plain:.2f}"]))
        table[name]["valid_json"], table[name]["p_humorous"] = valid, [funny, plain]
    text = "\n".join(lines)
    print(text)
    (OUT / f"multitask_{group}_table.md").write_text(text + "\n")
    write_json(OUT / f"multitask_{group}_table.json", table)


# ------------------------------------------------------------------ switching
HUMOR_PROMPT = ('Rate how funny each text is: 0 = plain, factual or sincere; 1 = faintly amusing; 2 = clearly written to be funny; 3 = very funny. '
                'Return {"id": <id>, "humor": 0|1|2|3} for every item. Output a JSON list only, same order.\nItems:\n{items}')


def rate_humor(texts, cache_path):
    """Luna humor level 0-3 of each text, cached by text hash (a changed text is rated again)."""
    cache = read_json(cache_path) if cache_path.exists() else {}
    key = lambda t: hashlib.sha1(t.encode()).hexdigest()[:16]  # noqa: E731
    pending = sorted({t for t in texts if t and key(t) not in cache})
    jobs = [pending[i:i + 10] for i in range(0, len(pending), 10)]

    def ask(chunk):
        listing = "\n".join(f"[{n}] {json.dumps(t, ensure_ascii=False)}" for n, t in enumerate(chunk))
        for _ in range(3):
            try:
                reply = ask_json(HUMOR_PROMPT.replace("{items}", listing), LUNA, agent=luna_judge.AGENT)
                if isinstance(reply, list) and len(reply) == len(chunk) and all(r.get("id") == n and int(r.get("humor", -1)) in range(4) for n, r in enumerate(reply)):
                    return [int(r["humor"]) for r in reply]
            except Exception:  # noqa: BLE001
                pass
        return None
    failed = 0
    for chunk, levels in zip(jobs, parallel(ask, jobs, workers=luna_judge.WORKERS)):
        if levels is None:
            failed += 1
            continue
        cache.update({key(t): lv for t, lv in zip(chunk, levels)})
    write_json(cache_path, cache)  # chunks that succeeded are kept even when others failed, so a rerun resumes
    if failed:
        raise RuntimeError(f"Luna failed on {failed} humor-rating chunk(s); rerun to resume")
    return {t: cache[key(t)] for t in texts if t}


def reply_field(row, key):
    parsed = extract_json(row["reply"])
    return text_of(parsed, key) if parsed else ""


def switch_metrics(name, gold):
    run = read_json(run_path(name))
    detect = run["detect"]
    said = np.array([row["score"].get("answer") == "humorous" for row in detect])
    funny = np.array([gold["detect"][row["id"]] == "humorous" for row in detect])
    claims = [(reply_field(row, "mechanism") not in ("", "none"), gold["explain"][row["id"]] != "none") for row in run["explain"]]
    rows = run["transform"][:HUMOR_N]  # eval ids are shuffled: a prefix is a fair sample
    texts = [reply_field(row, "text") for row in rows]
    return {"said": said, "funny": funny, "explain_claims_funny": np.mean([c for c, g in claims if g]), "explain_claims_none": np.mean([c for c, g in claims if not g]),
            "compare": np.mean([row["score"]["correct"] for row in run["compare"]]), "valid": np.mean([row["score"]["json_ok"] for rows in run.values() for row in rows]),
            "transform_texts": texts, "transform_direction": [gold["transform"][row["id"]] for row in rows]}


def stage_table_switch():
    bench = {t: {r["id"]: r for r in map(json.loads, open(luna_judge.BENCHMARK / f"{t}.jsonl"))} for t in ("detect", "explain", "transform")}
    gold = {"detect": {i: r["gold"]["label"] for i, r in bench["detect"].items()}, "explain": {i: r["gold"]["mechanism"] for i, r in bench["explain"].items()},
            "transform": {i: r["meta"]["direction"] for i, r in bench["transform"].items()}}
    names = ["raw"] + present("switch")
    lines = ["condition | detect P(H|funny)/P(H|plain) | explain claims humor: funny/none | compare acc | transform humor level (to_plain/to_funny) | valid JSON",
             "---|---|---|---|---|---"]
    rows, follow = {}, {}
    for name in names:
        m = switch_metrics(name, gold)
        levels = rate_humor(m["transform_texts"], OUT / "humor_cache.json")
        by_goal = {d: np.mean([levels[t] for t, g in zip(m["transform_texts"], m["transform_direction"]) if g == d and t]) for d in ("to_plain", "to_funny")}
        rows[name] = m
        lines.append(f"{name} | {m['said'][m['funny']].mean():.2f}/{m['said'][~m['funny']].mean():.2f} | {m['explain_claims_funny']:.2f}/{m['explain_claims_none']:.2f} | "
                     f"{m['compare']:.3f} | {by_goal['to_plain']:.2f}/{by_goal['to_funny']:.2f} | {m['valid']:.3f}")
    for kind, label in (("switch", "real"), ("swctl", "control")):
        for layer in sorted({n.split(":")[1] for n in names if n.startswith(kind)}, key=lambda x: -int(x[1:])):
            lo, hi = rows.get(f"{kind}:{layer}:p01"), rows.get(f"{kind}:{layer}:p99")
            if lo is not None and hi is not None:
                follow[f"{label}:{layer}"] = float(matthews_corrcoef(np.r_[np.zeros(len(lo["said"])), np.ones(len(hi["said"]))], np.r_[lo["said"], hi["said"]]))
    lines += ["", "follow-MCC of the detect answer with the requested setting (p01 -> not humorous, p99 -> humorous):"] + [f"{k}: {v:+.3f}" for k, v in follow.items()]
    text = "\n".join(lines)
    print(text)
    (OUT / "multitask_switch_table.md").write_text(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("judge", "table"), required=True)
    parser.add_argument("--group", default="zeroing")
    parser.add_argument("--n", type=int, default=None, help="judge only the first n items per task (stage 1: 30, then extend)")
    args = parser.parse_args()
    if args.stage == "judge":
        stage_judge(args.group, args.n)
    elif args.group == "switch":
        stage_table_switch()
    else:
        stage_table(args.group)
