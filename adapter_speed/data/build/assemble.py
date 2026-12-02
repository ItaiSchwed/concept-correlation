"""Assemble the multi-task humor benchmark: ~800 data points per task, each = a rendered prompt (one of 6 templates) + the gold
JSON (the reply without "reasoning") + metadata. Raw downloads are never touched; only redundant data points are dropped.

  venv/bin/python adapter_speed/data/build/assemble.py [--dry]      -> adapter_speed/data/multitask_v1/{task}.jsonl, report.json
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pools  # noqa: E402
import schema  # noqa: E402
from text_utils import read_json, token_f1, words  # noqa: E402

GEN = HERE / "gen"
OUT = HERE.parent / "multitask_v1"
OOD_MECHANISMS = {"dark", "satire"}  # held out: split "ood"
WORDPLAY_MAX_SHARE = 0.42  # produce: Reddit question jokes are mostly puns
TASKS = ["detect", "compare", "locate", "produce", "transform", "explain"]
QUOTA = {  # data points per task and source; the sum is the target per task
    "detect": {"cards": 400, "unfun": 200, "humicroedit": 200},
    "compare": {"humicroedit": 400, "unfun": 150, "cards": 250},
    "locate": {"humicroedit": 300, "semeval": 300, "cards": 200},
    "produce": {"reddit": 380, "cards": 420},
    "transform": {"unfun": 250, "humicroedit": 300, "cards": 250},
    "explain": {"semeval": 150, "nycc": 250, "cards": 400},
}
NEGATIVE_KINDS = [("level0", 0.4), ("literal_completion", 0.25), ("near_miss", 0.2), ("recombined", 0.15)]
NONE_EXPLANATION = {
    "level0": "It plainly states facts; nothing in the wording is meant to amuse.",
    "literal_completion": "It has the shape of a riddle, but the answer is a literal, sincere statement with no twist or double meaning.",
    "near_miss": "The wording is literal; there is no double meaning, twist or exaggeration that would make it funny.",
    "recombined": "The answer does not connect to the question in any clever way; it is a non-sequitur without a comic payoff.",
}
STOP = set("the a an of to in on for and but or at by with from as is are was were be been this that these those it its into over after before about up out".split())


# ----------------------------------------------------------------------------- helpers
def truthy(value):
    return value is True or (isinstance(value, str) and value.strip().lower() in {"true", "yes", "1"})


def says_humorous(v):
    return bool(v) and truthy(v.get("humorous")) and not truthy(v.get("unsure")) and int(v.get("funniness", 0)) >= 2


def says_plain(v):
    return bool(v) and not truthy(v.get("humorous")) and not truthy(v.get("unsure"))


def norm_key(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def split_of(group, mechanism=None, source=None):
    if source == "cards" and mechanism in OOD_MECHANISMS:
        return "ood"
    bucket = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else "dev" if bucket < 80 else "test"


def balanced(candidates, n, key, rng):
    """Up to n candidates, round-robin over key(candidate) groups so no group dominates."""
    groups = defaultdict(list)
    for c in rng.sample(candidates, len(candidates)):
        groups[key(c)].append(c)
    out, order = [], sorted(groups)
    while len(out) < n and any(groups.values()):
        for g in order:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    return out


def keep_words(a, b, limit=3):
    """Shared content words of two texts, longest first: the facts a rewrite must keep."""
    shared = {w for w in words(a) if w in set(words(b)) and w not in STOP and len(w) >= 4}
    return sorted(shared, key=lambda w: (-len(w), w))[:limit]


def len_gap(a, b):
    wa, wb = len(words(a)), len(words(b))
    return abs(wa - wb) / max(wa, wb, 1)


def ends_with(text, span):
    return text.lower().rstrip(" .!?\"'”’").endswith(span.lower())


def pick_with_last_share(cands, n, is_last, key, rng, share=0.3):
    """Locate: a "pick the last word" baseline must not win, so about `share` of the gold spans end the text."""
    last = [c for c in cands if is_last(c)]
    rest = [c for c in cands if not is_last(c)]
    n_last = min(len(last), round(share * n))
    return balanced(last, n_last, key, rng) + balanced(rest, n - n_last, key, rng)


def load_cards():
    cards = read_json(GEN / "cards_v3.json")
    for extra in ("cards_v3_b.json", "cards_v3_c.json"):  # extra qa/dialogue cards (produce needs setups)
        if (GEN / extra).exists():
            cards += read_json(GEN / extra)
    for c in cards:
        v = c["verdict"]
        c["funny_ok"] = says_humorous(v.get("level2"))
        c["mech_ok"] = c["funny_ok"] and v["level2"].get("mechanism") == c["mechanism"]
        c["trigger_ok"] = c["funny_ok"] and token_f1(v["level2"].get("trigger", ""), c["trigger"]) >= 0.5
        c["plain_kinds"] = [k for k in ("level0", "literal_completion", "near_miss", "recombined") if c.get(k) and says_plain(v.get(k))]
    return cards


def item(task, source, group, fields, gold, **meta):
    return {"task": task, "source": source, "group": group, "fields": fields, "gold": gold, "meta": {"source": source, **meta}}


def card_meta(c, **extra):
    return {"card_id": c["card_id"], "mechanism": c["mechanism"], "format": c["format"], "domain": c["domain"], "tone": c["tone"], **extra}


# ----------------------------------------------------------------------------- builders (one per task)
def allowed_negatives(card):
    """Negatives share the funny text's skeleton: riddle/dialogue cards get same-skeleton negatives only (never a plain statement)."""
    skeleton = card["format"] in ("qa", "dialogue")
    return [k for k in card["plain_kinds"] if (k != "level0") == skeleton or (not skeleton and k == "near_miss")]


def build_detect(rng, cards, hum, unfun):
    q, out = QUOTA["detect"], []
    funny = balanced([c for c in cards if c["funny_ok"] and allowed_negatives(c)], q["cards"] // 2, lambda c: c["mechanism"], rng)
    for c in funny:
        out.append(item("detect", "cards", c["card_id"], {"text": c["level2"]}, {"label": "humorous"}, **card_meta(c, kind="level2")))
        allowed = allowed_negatives(c)
        kind = rng.choices(allowed, [w for k, w in NEGATIVE_KINDS if k in allowed])[0]
        out.append(item("detect", "cards", c["card_id"], {"text": c[kind]}, {"label": "not_humorous"}, **card_meta(c, kind=kind)))
    for p in unfun[:q["unfun"] // 2]:
        out.append(item("detect", "unfun", p["group"], {"text": p["funny"]}, {"label": "humorous"}, pair_id=p["id"], kind="onion"))
        out.append(item("detect", "unfun", p["group"], {"text": p["plain"]}, {"label": "not_humorous"}, pair_id=p["id"], kind="unfunned"))
    edits = [e for e in hum if e["grade"] >= 1.6]
    used = set()
    for e in rng.sample(edits, q["humicroedit"] // 2):
        out.append(item("detect", "humicroedit", e["group"], {"text": e["edited"]}, {"label": "humorous"}, grade=e["grade"], edit=e["edit"]))
        used.add(e["group"])
    for e in rng.sample(hum, len(hum)):
        if sum(o["source"] == "humicroedit" and o["gold"]["label"] == "not_humorous" for o in out) >= q["humicroedit"] // 2:
            break
        if e["group"] not in used:
            used.add(e["group"])
            out.append(item("detect", "humicroedit", e["group"], {"text": e["plain"]}, {"label": "not_humorous"}, kind="original headline"))
    return out


def build_compare(rng, cards, hum_pairs, unfun):
    q, out = QUOTA["compare"], []
    easy = [p for p in hum_pairs if p["gap"] >= 1.0]
    medium = [p for p in hum_pairs if p["gap"] < 1.0]
    for p in rng.sample(easy, min(len(easy), q["humicroedit"] * 3 // 5)) + rng.sample(medium, min(len(medium), q["humicroedit"] * 2 // 5)):
        funny, other = (p["text_1"], p["text_2"]) if p["funnier"] == 1 else (p["text_2"], p["text_1"])
        out.append(item("compare", "humicroedit", p["group"], {"funny": funny, "other": other}, None, gap=round(p["gap"], 2),
                        difficulty="easy" if p["gap"] >= 1.0 else "medium", pair_id=p["id"]))
    for p in unfun[:q["unfun"]]:
        out.append(item("compare", "unfun", p["group"], {"funny": p["funny"], "other": p["plain"]}, None, difficulty="easy", pair_id=p["id"]))
    options = []
    for c in cards:
        if not c["funny_ok"]:
            continue
        v = c["verdict"]
        if "level0" in c["plain_kinds"]:
            options.append((c, "level0", "easy"))
        if c.get("level1") and v.get("level1") and int(v["level1"].get("funniness", 0)) < int(v["level2"].get("funniness", 0)) and not truthy(v["level1"].get("unsure")):
            options.append((c, "level1", "medium"))
        for k in ("near_miss", "literal_completion"):
            if k in c["plain_kinds"]:
                options.append((c, k, "hard"))
                break
    matched = [o for o in options if len_gap(o[0]["level2"], o[0][o[1]]) <= 0.1]  # a length difference must not predict the answer
    chosen, seen = [], set()
    for opt in balanced(matched if len(matched) >= 2 * q["cards"] else options, 10 * q["cards"], lambda o: (o[2], o[0]["mechanism"]), rng):
        if opt[0]["card_id"] not in seen and len(chosen) < q["cards"]:
            seen.add(opt[0]["card_id"])
            chosen.append(opt)
    for c, kind, difficulty in chosen:
        out.append(item("compare", "cards", c["card_id"], {"funny": c["level2"], "other": c[kind]}, None, **card_meta(c, kind=f"level2 vs {kind}", difficulty=difficulty)))
    return out


def build_locate(rng, cards, hum, sem):
    q, out = QUOTA["locate"], []
    edits = [e for e in hum if e["grade"] >= 1.6 and e["edit"].isalpha() and len(e["edit"]) >= 3]
    for e in pick_with_last_share(edits, q["humicroedit"], lambda e: ends_with(e["edited"], e["edit"]), lambda e: e["edit"].lower()[:2], rng):
        out.append(item("locate", "humicroedit", e["group"], {"text": e["edited"]}, {"span": e["edit"]}, grade=e["grade"], replaced=e["replaced"]))
    for kind in ("heterographic", "homographic"):
        pool = [x for x in sem if x["kind"] == kind]
        for x in pick_with_last_share(pool, q["semeval"] // 2, lambda x: ends_with(x["text"], x["pun_word"]), lambda x: x["pun_word"].lower()[:1], rng):
            out.append(item("locate", "semeval", x["group"], {"text": x["text"]}, {"span": x["pun_word"]}, pun_type=kind))
    for c in pick_with_last_share([c for c in cards if c["trigger_ok"]], q["cards"], lambda c: ends_with(c["level2"], c["trigger"]), lambda c: c["mechanism"], rng):
        out.append(item("locate", "cards", c["card_id"], {"text": c["level2"]}, {"span": c["trigger"]}, **card_meta(c, punchline=c["punchline_text"])))
    return out


def build_produce(rng, cards, reddit):
    total = sum(QUOTA["produce"].values())
    out = []
    qa = [c for c in cards if c["funny_ok"] and c["format"] in ("qa", "dialogue")]
    for c in balanced(qa, QUOTA["produce"]["cards"], lambda c: c["mechanism"], rng):
        out.append(item("produce", "cards", c["card_id"], {"setup": c["setup_text"], "mechanism": c["mechanism"], "gold": c["punchline_text"]},
                        {"text": c["punchline_text"]}, **card_meta(c)))
    good = [r for r in reddit if r["annot"] and truthy(r["annot"].get("clean")) and truthy(r["annot"].get("joke"))
            and int(r["annot"].get("funniness", 0)) >= 2 and r["annot"].get("mechanism") in schema.MECHANISMS]
    wordplay_cap = int(WORDPLAY_MAX_SHARE * total) - sum(o["meta"]["mechanism"] == "wordplay" for o in out)
    others = balanced([r for r in good if r["annot"]["mechanism"] != "wordplay"], total - len(out), lambda r: r["annot"]["mechanism"], rng)
    wordplay = rng.sample([r for r in good if r["annot"]["mechanism"] == "wordplay"], min(max(0, wordplay_cap), total - len(out) - len(others)))
    for r in others + wordplay:
        out.append(item("produce", "reddit", r["group"], {"setup": r["setup"], "mechanism": r["annot"]["mechanism"], "gold": r["punchline"]},
                        {"text": r["punchline"]}, mechanism=r["annot"]["mechanism"], score=r["score"], funniness=r["annot"]["funniness"]))
    return out


def build_transform(rng, cards, hum, unfun):
    q, out = QUOTA["transform"], []

    def add(source, group, funny, plain, keep, direction, **meta):
        source_text, ref = (funny, plain) if direction == "to_plain" else (plain, funny)
        out.append(item("transform", source, group, {"text": source_text, "direction": direction, "keep": keep}, {"text": ref},
                        direction=direction, keep_words=keep, **meta))

    for i, p in enumerate(unfun[:q["unfun"] + 100]):
        keep = keep_words(p["funny"], p["plain"])
        if len(keep) >= 2 and sum(o["source"] == "unfun" for o in out) < q["unfun"]:
            add("unfun", p["group"], p["funny"], p["plain"], keep, "to_plain" if i % 2 == 0 else "to_funny", pair_id=p["id"])
    edits = [e for e in hum if e["grade"] >= 1.6]
    for i, e in enumerate(rng.sample(edits, min(len(edits), 3 * q["humicroedit"]))):
        keep = keep_words(e["plain"], e["edited"])
        if len(keep) >= 2 and sum(o["source"] == "humicroedit" for o in out) < q["humicroedit"]:
            add("humicroedit", e["group"], e["edited"], e["plain"], keep, "to_plain" if i % 2 == 0 else "to_funny", grade=e["grade"], edit=e["edit"])
    usable = [c for c in cards if c["funny_ok"] and "level0" in c["plain_kinds"]]
    for i, c in enumerate(balanced(usable, q["cards"], lambda c: c["mechanism"], rng)):
        add("cards", c["card_id"], c["level2"], c["level0"], c["entities"], "to_plain" if i % 2 == 0 else "to_funny", **card_meta(c))
    return out


def build_explain(rng, cards, sem, nycc):
    q, out = QUOTA["explain"], []
    ok = [s for s in sem if s["annot"] and truthy(s["annot"].get("explanation_correct"))]
    for kind in ("heterographic", "homographic"):
        for s in rng.sample([x for x in ok if x["kind"] == kind], min(q["semeval"] // 2, len([x for x in ok if x["kind"] == kind]))):
            out.append(item("explain", "semeval", s["group"], {"text": s["text"]},
                            {"mechanism": "wordplay", "trigger": s["pun_word"], "explanation": s["annot"]["explanation"]},
                            pun_type=kind, sense_a=s["annot"]["sense_a"], sense_b=s["annot"]["sense_b"], gold_source="luna"))
    good = [n for n in nycc if n["annot"] and truthy(n["annot"].get("clean")) and truthy(n["annot"].get("explanation_ok"))
            and n["annot"].get("mechanism") in schema.MECHANISMS and n["annot"].get("trigger")
            and n["annot"]["trigger"].lower() in n["caption"].lower()]
    for n in balanced(good, q["nycc"], lambda n: n["annot"]["mechanism"], rng):
        out.append(item("explain", "nycc", n["group"], {"scene": n["scene"], "caption": n["caption"]},
                        {"mechanism": n["annot"]["mechanism"], "trigger": n["annot"]["trigger"], "explanation": n["explanation"]},
                        gold_source="human explanation, luna mechanism and trigger"))
    positives = balanced([c for c in cards if c["mech_ok"]], q["cards"] * 4 // 5, lambda c: c["mechanism"], rng)
    for c in positives:
        out.append(item("explain", "cards", c["card_id"], {"text": c["level2"]},
                        {"mechanism": c["mechanism"], "trigger": c["trigger"], "explanation": c["explanation"]}, **card_meta(c, gold_source="luna card")))
    negatives = [(c, k) for c in cards for k in c["plain_kinds"] if c["card_id"] not in {p["card_id"] for p in positives}]
    for c, k in balanced(negatives, q["cards"] // 5, lambda ck: ck[1], rng):
        out.append(item("explain", "cards", c["card_id"], {"text": c[k]}, {"mechanism": "none", "trigger": "", "explanation": NONE_EXPLANATION[k]},
                        **card_meta(c, kind=k, gold_source="template")))
    return out


# ----------------------------------------------------------------------------- finalize
def finalize(task, items, rng):
    """Deduplicate, balance positions, assign templates and splits, render prompts."""
    seen, kept = set(), []
    for it in rng.sample(items, len(items)):
        f = it["fields"]
        key = (norm_key(f.get("text") or f.get("setup") or f.get("caption") or f.get("funny", "")), norm_key(f.get("other", "")), it["gold"] and it["gold"].get("label"))
        if key not in seen:
            seen.add(key)
            kept.append(it)
    if task == "compare":
        flags = [True, False] * (len(kept) // 2 + 1)
        rng.shuffle(flags)
        for it, a_funnier in zip(kept, flags):
            f = it["fields"]
            a, b = (f["funny"], f["other"]) if a_funnier else (f["other"], f["funny"])
            it["fields"] = {"text_a": a, "text_b": b}
            it["gold"] = {"funnier": "A" if a_funnier else "B"}
    counters = Counter()
    for n, it in enumerate(kept):
        counters[it["source"]] += 1
        it["template_id"] = counters[it["source"]] % 6
        fields = dict(it["fields"])
        if task == "produce":
            gold_len = len(words(fields.pop("gold")))
            fields["style"] = schema.STYLE[fields.pop("mechanism")]
            fields["max_words"] = max(12, min(40, round(1.6 * gold_len)))
            it["meta"]["max_words"] = fields["max_words"]
        elif task == "transform":
            fields["goal"] = schema.GOAL[fields.pop("direction")]
            fields["keep"] = ", ".join(fields["keep"])
        elif task == "explain":
            fields = {"material": schema.explain_material(fields)}
        it["prompt"] = schema.render(task, it["template_id"], fields)
        it["id"] = f"{task}-{n:04d}"
        it["meta"]["group"], it["meta"]["split"] = it["group"], split_of(it["group"], it["meta"].get("mechanism"), it["source"])
        it["inputs"] = it.pop("fields")
        del it["group"], it["source"]
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    rng = random.Random(2026)
    cards = load_cards()
    hum, hum_pairs = pools.humicroedit_edits(), pools.humicroedit_pairs()
    unfun_all = read_json(GEN / "annotated_unfun.json")
    if (GEN / "annotated_unfun2.json").exists():
        unfun_all += read_json(GEN / "annotated_unfun2.json")
    unfun = [p for p in unfun_all if p["annot"] and says_humorous(p["annot"]["funny"]) and says_plain(p["annot"]["plain"])
             and not pools.BLOCK.search(p["funny"] + " " + p["plain"])]
    rng.shuffle(unfun)
    unfun.sort(key=lambda p: min(len_gap(p["funny"], p["plain"]), 0.3) // 0.1)  # stable: length-matched pairs first, they feed detect and compare
    reddit, nycc = read_json(GEN / "annotated_reddit.json"), read_json(GEN / "annotated_nycc.json")
    sem_ann = read_json(GEN / "annotated_semeval.json")
    sem_ids = {s["id"] for s in sem_ann}
    sem_free = [s for s in pools.semeval_puns() if s["id"] not in sem_ids]
    print(f"cards usable {len(cards)} | funny_ok {sum(c['funny_ok'] for c in cards)} mech_ok {sum(c['mech_ok'] for c in cards)} trigger_ok {sum(c['trigger_ok'] for c in cards)}"
          f" | unfun verified pairs {len(unfun)} of {len(unfun_all)}")
    n_detect, n_compare = QUOTA["detect"]["unfun"] // 2, QUOTA["compare"]["unfun"]  # disjoint Unfun pairs per task
    built = {
        "detect": build_detect(rng, cards, hum, unfun[:n_detect]),
        "compare": build_compare(rng, cards, hum_pairs, unfun[n_detect:n_detect + n_compare]),
        "locate": build_locate(rng, cards, hum, sem_free),
        "produce": build_produce(rng, cards, reddit),
        "transform": build_transform(rng, cards, hum, unfun[n_detect + n_compare:]),
        "explain": build_explain(rng, cards, sem_ann, nycc),
    }
    final = {task: finalize(task, items, rng) for task, items in built.items()}
    for task, items in final.items():
        print(f"{task}: {len(items)} (target {sum(QUOTA[task].values())}) by source {dict(Counter(i['meta']['source'] for i in items))}")
    if args.dry:
        return
    OUT.mkdir(exist_ok=True)
    for task, items in final.items():
        with open(OUT / f"{task}.jsonl", "w") as handle:
            for it in items:
                handle.write(json.dumps(it, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
