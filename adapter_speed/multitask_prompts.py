"""Prompt anatomy and fit pool for strict erasure on the multi-task benchmark (Step 7.1 and 7.2).

Every chat-formatted prompt is split into three regions at token level:
  pre   tokens before the item (the instruction): causal attention means they cannot depend on the item, so they are never edited
  item  the humor-bearing text (text, both texts of a compare, the setup of a produce, the material of an explain)
  post  everything after the item (format instruction, chat tail); the answer is generated after it
The fit pool renders funny and plain texts, disjoint from the evaluation items, in every one of the 36 templates.

  venv/bin/python adapter_speed/multitask_prompts.py --check      # round-trip every benchmark prompt and print the anatomy
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "data" / "build"))
from schema import GOAL, STYLE, TEMPLATES, explain_material, render  # noqa: E402
from text_utils import read_json  # noqa: E402

BENCH = HERE / "data" / "multitask_v1"
GEN = HERE / "data" / "build" / "gen"
SYSTEM = "/no_think"
TASKS = ["detect", "compare", "locate", "produce", "transform", "explain"]
EDITED = ["detect", "compare", "locate", "transform", "explain"]  # produce has no humorous item in its prompt: the item axis has nothing to erase
STOP = set("the a an of to in on for and but or at by with from as is are was were be been this that these those it its into over after before about up out".split())


def load_tokenizer():
    from transformers import AutoTokenizer
    from train_smollm3 import MODEL_PATH
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def chat_text(tok, prompt):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def fields_from_inputs(task, inputs, meta):
    """The template fields of a benchmark item (inverse of how assemble.py stored them)."""
    if task == "produce":
        return {"setup": inputs["setup"], "style": STYLE[inputs["mechanism"]], "max_words": meta["max_words"]}
    if task == "transform":
        return {"text": inputs["text"], "goal": GOAL[inputs["direction"]], "keep": ", ".join(inputs["keep"])}
    if task == "explain":
        return {"material": explain_material(inputs)}
    return {k: inputs[k] for k in (("text_a", "text_b") if task == "compare" else ("text",))}


def item_strings(task, fields):
    """First and last string of the item inside the prompt."""
    if task == "compare":
        return fields["text_a"], fields["text_b"]
    key = {"produce": "setup", "explain": "material"}.get(task, "text")
    return fields[key], fields[key]


def anatomy(tok, rows):
    """rows: dicts with task, prompt, fields -> [(n_tokens, item_start, item_end)] in unpadded chat-token indices."""
    out = []
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        texts = [chat_text(tok, r["prompt"]) for r in batch]
        enc = tok(texts, add_special_tokens=False, return_offsets_mapping=True, padding=False)
        for r, text, ids, offsets in zip(batch, texts, enc["input_ids"], enc["offset_mapping"]):
            first, last = item_strings(r["task"], r["fields"])
            s = text.find(first)
            e = text.find(last, s) + len(last) if s >= 0 else -1
            if s < 0 or e < 0:
                raise RuntimeError(f"item not found in prompt of {r.get('id')}")
            inside = [i for i, (a, b) in enumerate(offsets) if b > s and a < e]
            out.append((len(ids), inside[0], inside[-1] + 1))
    return out


def benchmark_rows():
    rows = []
    for task in TASKS:
        for line in open(BENCH / f"{task}.jsonl"):
            item = json.loads(line)
            rows.append({"id": item["id"], "task": task, "template_id": item["template_id"], "prompt": item["prompt"], "meta": item["meta"],
                         "fields": fields_from_inputs(task, item["inputs"], item["meta"]), "inputs": item["inputs"], "gold": item["gold"]})
    return rows


def norm(text):
    return " ".join(text.lower().split())


def eval_texts(rows):
    """Every text that appears in a benchmark prompt: the fit pool must not contain any of them."""
    seen = set()
    for r in rows:
        for key in ("text", "text_a", "text_b", "setup"):
            if key in r["inputs"]:
                seen.add(norm(r["inputs"][key]))
        if r["task"] == "explain" and r["inputs"].get("caption"):
            seen.add(norm(r["inputs"]["caption"]))
    return seen


def build_pool(seen, seed=0):
    """{"funny": [(text, source)], "plain": [(text, source)]}, verified or rated labels only, disjoint from `seen`."""
    import pools
    from assemble import says_humorous, says_plain  # cached Luna verdicts only
    rng = random.Random(seed)
    pool = {"funny": [], "plain": []}

    def add(label, text, source):
        if norm(text) not in seen:
            pool[label].append((text, source))
            seen.add(norm(text))

    hum = [e for e in pools.humicroedit_edits() if e["grade"] >= 1.6]
    rng.shuffle(hum)
    plain_rows = pools.humicroedit_edits()
    rng.shuffle(plain_rows)
    eval_plain = {norm(t) for t in seen}
    for e in hum[:2500]:
        if norm(e["plain"]) not in eval_plain:  # a sibling of an evaluated headline would leak the original
            add("funny", e["edited"], "humicroedit")
    for e in plain_rows[:3000]:
        add("plain", e["plain"], "humicroedit")
    for name in ("annotated_unfun.json", "annotated_unfun2.json"):
        for p in read_json(GEN / name):
            if p["annot"] and says_humorous(p["annot"]["funny"]) and says_plain(p["annot"]["plain"]):
                add("funny", p["funny"], "unfun")
                add("plain", p["plain"], "unfun")
    for name in ("cards_v3.json", "cards_v3_b.json", "cards_v3_c.json", "cards_fit_d.json"):  # the last one is fit-only cards (step 7)
        if not (GEN / name).exists():
            continue
        for c in read_json(GEN / name):
            v = c["verdict"]
            if says_humorous(v.get("level2")):
                add("funny", c["level2"], "cards")
            for key in ("level0", "literal_completion", "near_miss"):
                if c.get(key) and v.get(key) and says_plain(v[key]):
                    add("plain", c[key], "cards")
    return pool


def content_words(text, limit=3):
    words = sorted({w for w in "".join(ch if ch.isalnum() else " " for ch in text.lower()).split() if w not in STOP and len(w) >= 4}, key=lambda w: (-len(w), w))
    return words[:limit]


SOURCE_WEIGHTS = {"humicroedit": 0.4, "unfun": 0.2, "cards": 0.4}  # about the mix of the evaluation items; identical for both classes, so source cannot carry the label


def render_fit(pool, per_template, seed=1):
    """per_template prompts for each of the 30 edited templates, half funny and half plain; item labels are independent of goal and style."""
    rng = random.Random(seed)
    by_source = {name: defaultdict(list) for name in pool}
    for name, entries in pool.items():
        for text, source in entries:
            by_source[name][source].append(text)

    def draw(name):
        source = rng.choices(list(SOURCE_WEIGHTS), weights=list(SOURCE_WEIGHTS.values()))[0]
        return rng.choice(by_source[name][source]), source
    rows = []
    for task in EDITED:
        for template_id in range(len(TEMPLATES[task])):
            for label, name in ((1, "funny"), (0, "plain")):
                for _ in range(per_template // 2):
                    text, source = draw(name)
                    if task == "compare":
                        other, _s = draw(name)
                        fields = {"text_a": text, "text_b": other}
                    elif task == "transform":
                        keep = content_words(text, 3) or ["text"]
                        fields = {"text": text, "goal": GOAL[rng.choice(list(GOAL))], "keep": ", ".join(keep)}
                    elif task == "explain":
                        fields = {"material": explain_material({"text": text})}
                    else:
                        fields = {"text": text}
                    rows.append({"task": task, "template_id": template_id, "label": label, "source": source, "fields": fields,
                                 "prompt": render(task, template_id, fields)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.parse_args()
    tok = load_tokenizer()
    rows = benchmark_rows()
    bad = [r["id"] for r in rows if render(r["task"], r["template_id"], r["fields"]) != r["prompt"]]
    print(f"round trip: {len(rows) - len(bad)}/{len(rows)} benchmark prompts re-render exactly", "BAD: " + str(bad[:5]) if bad else "")
    spans = anatomy(tok, rows)
    by_task = defaultdict(list)
    for r, (n, s, e) in zip(rows, spans):
        by_task[r["task"]].append((s, e - s, n - e))
    for task, v in by_task.items():
        pre, item, post = zip(*v)
        print(f"{task:10s} pre {min(pre)}-{max(pre)} | item {min(item)}-{max(item)} | post {min(post)}-{max(post)}")
    seen = eval_texts(rows)
    pool = build_pool(set(seen))
    print({k: dict(Counter(s for _, s in v)) for k, v in pool.items()}, "| eval texts excluded:", len(seen))


if __name__ == "__main__":
    main()
