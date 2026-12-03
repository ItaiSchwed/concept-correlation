"""Cards for the multi-task humor dataset (DESIGN_MULTITASK.md): Luna writes them, scripts check them, a separate blind
Luna pass verifies them. One card = one scenario in one mechanism/format, with a funny text, a mild one, a plain one and
hard negatives over the same facts.

  venv/bin/python -u adapter_speed/data/build/build_cards.py --stage generate   # 480 cells, 6 per call, cached
  venv/bin/python -u adapter_speed/data/build/build_cards.py --stage verify     # script checks + blind verification
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))
from text_utils import squash, squash_tree, words  # noqa: E402
from data_gen import LUNA, ask_json, parallel  # noqa: E402

GEN = HERE / "gen"
WORKERS = int(os.environ.get("LUNA_WORKERS", "3"))  # more concurrent CLI calls made Luna answer "no response"
AGENT = "concept-data-luna"
MECHANISMS = {
    "wordplay": "a pun or double meaning: one word or phrase is read two ways",
    "incongruity": "an absurd or surreal twist that violates the expectation the setup built",
    "irony": "sarcasm, understatement or saying the opposite of what is meant",
    "observational": "a relatable everyday truth stated with comic exaggeration",
    "self_deprecating": "the speaker mocks themselves or their own shortcomings",
    "dark": "a morbid subject treated lightly (no real tragedies, no protected groups, nothing graphic)",
    "satire": "parody of news, institutions or corporate speak",
    "deadpan": "an anti-joke: flat literal delivery with a subtle twist",
}
FORMATS = {
    "one_liner": "ONE sentence of 10-30 words. setup and punchline are empty strings.",
    "qa": "a question then its answer: level2 = setup + ' ' + punchline; setup ends with '?'.",
    "dialogue": "two lines 'A: ...\\nB: ...': setup is A's line, punchline is B's line, level2 = setup + '\\n' + punchline.",
    "headline": "ONE news-headline style sentence of 8-20 words. setup and punchline are empty strings.",
    "micro_story": "2-3 sentences, 25-55 words in total. setup and punchline are empty strings.",
}
DOMAINS = ["work", "technology", "family", "food", "animals", "science", "travel", "school"]
TONES = ["dry", "playful", "cynical", "wholesome"]
PER_CALL = 6
# set a: all formats, 60 per mechanism; set b: extra qa/dialogue cards (they feed produce), 30 per mechanism
SETS = {"a": {"per_mechanism": 60, "formats": list(FORMATS), "prefix": "cards_gen_", "verify": "cards_verify_", "id": "c", "out": "cards_v3.json", "seed": 7},
        "b": {"per_mechanism": 30, "formats": ["qa", "dialogue"], "prefix": "cards_gen_b_", "verify": "cards_verify_b_", "id": "d", "out": "cards_v3_b.json", "seed": 17},
        # set c: the produce task is wordplay-heavy (Reddit question jokes are puns), so add qa/dialogue cards for the other mechanisms
        "c": {"per_mechanism": 36, "formats": ["qa", "dialogue"], "prefix": "cards_gen_c_", "verify": "cards_verify_c_", "id": "e", "out": "cards_v3_c.json", "seed": 27,
              "mechanisms": [m for m in MECHANISMS if m != "wordplay"]},
        # set d: FIT-ONLY cards for the eraser fit pool (step 7); deliberately not read by assemble.py, so the benchmark stays unchanged
        "d": {"per_mechanism": 60, "formats": list(FORMATS), "prefix": "cards_gen_d_", "verify": "cards_verify_d_", "id": "f", "out": "cards_fit_d.json", "seed": 37}}
BANNED = re.compile(r"\b(joke|jokes|funny|hilarious|pun|humor|humour|comedy|laugh\w*)\b", re.I)
KINDS = ["level2", "level1", "level0", "literal_completion", "near_miss", "recombined"]

GEN_PROMPT = """You write test items for a humor dataset. For EACH cell below write ONE card about a NEW, concrete, harmless scenario
(no protected groups, nothing sexual or graphic, no real named people, no famous or well-known jokes: invent fresh material).

Mechanisms: {mechanisms}
Formats: {formats}

Card fields (all strings unless noted):
- entities: list of 2-3 short words or noun phrases (lower case) that appear verbatim in level2, level1 and level0.
- setup, punchline: as the format says (empty strings for one_liner, headline, micro_story).
- level2: the funny text, clearly written to amuse through the cell's mechanism, in the cell's format. Never use the words joke, funny, hilarious, pun, humor, comedy, laugh.
- trigger: the SHORTEST exact span (1-6 words, copied verbatim from level2) that carries the humor (the pun word, the pivot of the twist, the ironic phrase).
- senses: for wordplay a list of the two meanings in a few words each; otherwise [].
- level1: only mildly amusing version over the same facts and entities (same format).
- level0: a plain, sincere, factual statement of the same facts and entities, one or two sentences, NOT in riddle or dialogue form.
- literal_completion: for qa and dialogue only: same skeleton as level2 (same setup) but a sincere literal answer with no humor; else "".
- near_miss: level2 with the trigger replaced by a literal or neutral word so the humor disappears; every other word unchanged.
- explanation: one or two sentences saying why level2 is funny; name the mechanism and the trigger.
Length: level0 and level2 within 30 percent of each other in words. Vary sentence openings; do not reuse a template across cards.

Cells:
{cells}

Return JSON only: a list with one object per cell, same order, keys: entities, setup, punchline, level2, trigger, senses, level1, level0, literal_completion, near_miss, explanation."""

VERIFY_PROMPT = """Judge each text blind. For every item return {{"id": <id>, "humorous": true|false, "funniness": 0|1|2|3, "unsure": true|false,
"trigger": "<shortest exact span copied from the text that carries the humor, or empty>", "mechanism": one of {mechs} or "none"}}.
humorous = written to be funny (a joke, pun, witty or ironic remark, absurd twist). Plain statements, literal answers and
texts that merely sound like a riddle are NOT humorous. Be strict; do not guess a joke into existence. Output a JSON list only, same order.
Items:
{items}"""


def cells(cfg):
    rng = random.Random(cfg["seed"])
    out = []
    for mechanism in cfg.get("mechanisms", MECHANISMS):
        fmts = (cfg["formats"] * cfg["per_mechanism"])[:cfg["per_mechanism"]]
        rng.shuffle(fmts)
        for i in range(cfg["per_mechanism"]):
            out.append({"mechanism": mechanism, "format": fmts[i], "domain": DOMAINS[i % len(DOMAINS)],
                        "tone": TONES[(i // 2) % len(TONES)]})
    rng.shuffle(out)
    return out


def gen_prompt(batch):
    lines = [f'{i + 1}. mechanism={c["mechanism"]}; format={c["format"]}; domain={c["domain"]}; tone={c["tone"]}' for i, c in enumerate(batch)]
    return GEN_PROMPT.format(mechanisms="; ".join(f"{k} = {v}" for k, v in MECHANISMS.items()),
                             formats="; ".join(f"{k} = {v}" for k, v in FORMATS.items()), cells="\n".join(lines))


def stage_generate(cfg):
    GEN.mkdir(exist_ok=True)
    allcells = cells(cfg)
    jobs = [(i, allcells[i:i + PER_CALL]) for i in range(0, len(allcells), PER_CALL)]

    def run(job):
        index, batch = job
        cache = GEN / f"{cfg['prefix']}{index:04d}.json"
        if cache.exists():
            return
        reply = ask_json(gen_prompt(batch), LUNA, agent=AGENT)
        if not isinstance(reply, list) or len(reply) != len(batch):
            raise RuntimeError(f"batch {index}: expected {len(batch)} cards")
        cache.write_text(json.dumps([{**cell, **card} for cell, card in zip(batch, reply)], ensure_ascii=False, indent=1))
        print(f"batch {index} ok", flush=True)

    def safe(job):
        try:
            run(job)
        except Exception as error:  # noqa: BLE001 - a failed batch is retried by the next run
            print(f"batch {job[0]} FAILED: {error}", flush=True)

    parallel(safe, jobs, workers=WORKERS)
    print("generated batches:", len(list(GEN.glob(f"{cfg['prefix']}[0-9]*.json"))), "of", len(jobs))


def normalize_card(card):
    """Undo the CLI line wrapping; dialogue keeps one newline between the A and B lines and gets tag-free setup/punchline fields."""
    card = squash_tree(card)
    if card["format"] == "dialogue":
        for key in ("level2", "level1", "literal_completion", "near_miss"):
            card[key] = re.sub(r" (B:)", r"\n\1", card.get(key, ""))
        card["setup_text"] = re.sub(r"^A:\s*", "", card.get("setup", ""))
        card["punchline_text"] = re.sub(r"^B:\s*", "", card.get("punchline", ""))
    else:
        card["setup_text"], card["punchline_text"] = card.get("setup", ""), card.get("punchline", "")
    return card


def check_card(card):
    """Script checks; returns a list of problems (empty = card usable)."""
    problems = []
    for key in ("entities", "level2", "level1", "level0", "trigger", "near_miss", "explanation", "setup", "punchline"):
        if key not in card:
            return [f"missing {key}"]
    l2, l1, l0 = card["level2"], card["level1"], card["level0"]
    if not isinstance(card["entities"], list) or not 2 <= len(card["entities"]) <= 3:
        problems.append("entities")
    elif not all(e.lower() in l2.lower() and e.lower() in l0.lower() for e in card["entities"]):
        problems.append("entity missing in level2/level0")
    if not card["trigger"] or card["trigger"].lower() not in l2.lower() or len(words(card["trigger"])) > 6:
        problems.append("trigger not a short substring of level2")
    if BANNED.search(l2) or BANNED.search(l1):
        problems.append("banned word")
    if not 0.7 <= len(words(l0)) / max(1, len(words(l2))) <= 1.3:
        problems.append("level0/level2 length gap above 30%")
    if len({l2.lower(), l1.lower(), l0.lower()}) < 3:
        problems.append("realizations identical")
    nm = card["near_miss"]
    if nm and (card["trigger"].lower() in nm.lower() or nm.lower() == l2.lower()):
        card["near_miss"] = ""  # unusable near miss: drop that kind only
    if card["format"] in ("qa", "dialogue"):
        if not card["setup"] or not card["punchline"] or card["setup_text"] not in l2 or card["punchline_text"] not in l2:
            problems.append("setup/punchline not in level2")
    return problems


def recombine(cards):
    """qa/dialogue only: this card's setup with the punchline of another card of the same format (a non-sequitur)."""
    rng = random.Random(11)
    by_format = {}
    for card in cards:
        if card["format"] in ("qa", "dialogue"):
            by_format.setdefault(card["format"], []).append(card)
    for pool in by_format.values():
        for card in pool:
            other = rng.choice([c for c in pool if c["card_id"] != card["card_id"] and c["domain"] != card["domain"]])
            glue = " " if card["format"] == "qa" else "\nB: "
            card["recombined"] = card["setup"] + glue + other["punchline_text"]
            card["recombined_from"] = other["card_id"]


def stage_verify(cfg):
    cards = []
    for path in sorted(GEN.glob(f"{cfg['prefix']}[0-9]*.json")):
        cards += json.loads(path.read_text())
    cards = [normalize_card(card) for card in cards]
    for i, card in enumerate(cards):
        card["card_id"] = f"{cfg['id']}{i:04d}"
    usable = []
    dropped = {}
    for card in cards:
        problems = check_card(card)
        for p in problems:
            dropped[p] = dropped.get(p, 0) + 1
        if not problems:
            usable.append(card)
    print(f"cards generated {len(cards)}; pass script checks {len(usable)}; problems {dropped}")
    recombine(usable)
    items = [(f'{c["card_id"]}|{k}', c[k]) for c in usable for k in KINDS if c.get(k)]
    random.Random(cfg["seed"] + 3).shuffle(items)
    chunks = [items[i:i + 50] for i in range(0, len(items), 50)]
    mech_list = ", ".join(MECHANISMS)

    def verify(job):
        index, chunk = job
        cache = GEN / f"{cfg['verify']}{index:04d}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        listing = "\n".join(f"[{n}] {json.dumps(text, ensure_ascii=False)}" for n, (_, text) in enumerate(chunk))
        for _ in range(3):
            try:
                reply = ask_json(VERIFY_PROMPT.format(mechs=mech_list, items=listing), LUNA, agent=AGENT)
                if isinstance(reply, list) and len(reply) == len(chunk):
                    out = [{"key": key, **squash_tree({k: v for k, v in r.items() if k != "id"})} for (key, _), r in zip(chunk, reply)]
                    cache.write_text(json.dumps(out, ensure_ascii=False))
                    print(f"verify chunk {index} ok", flush=True)
                    return out
            except Exception as error:  # noqa: BLE001
                print(f"verify chunk {index} retry: {error}", flush=True)
        return []

    verdicts = {}
    for chunk_out in parallel(verify, list(enumerate(chunks)), workers=WORKERS):
        for row in chunk_out:
            card_id, kind = row["key"].split("|")
            verdicts.setdefault(card_id, {})[kind] = row
    for card in usable:
        card["verdict"] = verdicts.get(card["card_id"], {})
    (GEN / cfg["out"]).write_text(json.dumps(usable, ensure_ascii=False, indent=1))
    print("wrote", len(usable), "cards with verdicts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("generate", "verify"), required=True)
    parser.add_argument("--set", choices=list(SETS), default="a")
    args = parser.parse_args()
    {"generate": stage_generate, "verify": stage_verify}[args.stage](SETS[args.set])


if __name__ == "__main__":
    main()
