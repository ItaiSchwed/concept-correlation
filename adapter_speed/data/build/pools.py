"""Candidate pools from the downloaded external datasets (adapter_speed/data/external/, never modified).

Each loader returns plain dicts; Luna annotation and the final selection happen later (annotate.py, assemble.py).
"""
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

EXT = Path(__file__).resolve().parents[1] / "external"
HUM = EXT / "humicroedit/unpacked/semeval-2020-task-7-dataset"
UNF = EXT / "unfun_paper_repo/unpacked/Getting-Serious-With-LLMs-main/datasets/unfun/unfun_processed/paired"
SEM = EXT / "semeval2017_puns/unpacked/semeval2017_task7/data/test"
NYCC = EXT / "newyorker_caption_contest"
MARKER = re.compile(r"<([^/<>]+)/>")
BLOCK = re.compile(r"\b(fuck\w*|shit\w*|sex\w*|rape\w*|nazi\w*|dick\w*|cock\w*|pussy|cum|porn\w*|nigg\w*|fag\w*|retard\w*|penis|vagina|"
                   r"boob\w*|tits?|whore\w*|slut\w*|bitch\w*|cunt|masturbat\w*|molest\w*|pedo\w*|suicid\w*|holocaust|hitler|"
                   r"abort\w*|terroris\w*|blowjob|orgasm\w*|rapist|incest|kill\w*|murder\w*|bomb\w*)\b", re.I)


def _fix_double_quotes(text):
    """Attach straight double quotes to the words they enclose (open: no space after; close: no space before)."""
    parts = text.split('"')
    if len(parts) % 2 == 0:  # unbalanced: leave as is
        return text
    out = parts[0]
    for i in range(1, len(parts)):
        out = out + '"' + parts[i].lstrip() if i % 2 == 1 else out.rstrip() + '"' + parts[i]
    return out


def detok(text):
    """Undo the whitespace tokenization of Humicroedit and SemEval-2017 texts."""
    text = text.replace("' '", '"')
    text = re.sub(r"(\w) (n[’']t)\b", r"\1\2", text)
    text = re.sub(r"\s+([,.;:!?%)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"(\w) ' (\w)", r"\1'\2", text)
    text = re.sub(r"(\w)'\s(s|m|d|ll|re|ve|t)\b", r"\1'\2", text)
    text = re.sub(r"([‘“]) ", r"\1", text)
    text = re.sub(r" ([’”])", r"\1", text)
    return re.sub(r"\s+", " ", _fix_double_quotes(text)).strip()


def humicroedit_edits():
    """Funny-edit pool. gold trigger = the edit word. grade = mean of five crowd ratings (0-3)."""
    rows = []
    for name in ("train", "dev", "test", "train_funlines"):
        frame = pd.read_csv(HUM / "subtask-1" / f"{name}.csv", keep_default_na=False)
        for r in frame.itertuples():
            marker = MARKER.search(r.original)
            if not marker:
                continue
            plain = detok(MARKER.sub(marker.group(1), r.original))
            edited = detok(MARKER.sub(r.edit, r.original))
            if BLOCK.search(plain + " " + edited):
                continue
            rows.append({"id": f"hum1-{name}-{r.id}", "plain": plain, "edited": edited, "edit": r.edit,
                         "replaced": marker.group(1), "grade": float(r.meanGrade), "group": plain.lower()})
    return rows


def humicroedit_pairs():
    """Same-headline pairs with both edited versions; gold funnier = the higher meanGrade. gap = grade difference."""
    rows = []
    for name in ("train", "dev", "test", "train_funlines"):
        frame = pd.read_csv(HUM / "subtask-2" / f"{name}.csv", keep_default_na=False)
        for r in frame.itertuples():
            m1, m2 = MARKER.search(r.original1), MARKER.search(r.original2)
            if not (m1 and m2):
                continue
            plain1, plain2 = detok(MARKER.sub(m1.group(1), r.original1)), detok(MARKER.sub(m2.group(1), r.original2))
            g1, g2 = float(r.meanGrade1), float(r.meanGrade2)
            if plain1 != plain2 or abs(g1 - g2) < 0.5 or r.edit1.lower() == r.edit2.lower() or BLOCK.search(f"{plain1} {r.edit1} {r.edit2}"):
                continue
            rows.append({"id": f"hum2-{name}-{r.id}", "plain": plain1, "text_1": detok(MARKER.sub(r.edit1, r.original1)),
                         "text_2": detok(MARKER.sub(r.edit2, r.original2)), "edit_1": r.edit1, "edit_2": r.edit2,
                         "grade_1": g1, "grade_2": g2, "gap": abs(g1 - g2), "funnier": 1 if g1 > g2 else 2, "group": plain1.lower()})
    return rows


def _unfun_case(unfunned, onion):
    """Give the crowd-written headline the Onion's Title Case: words seen in the Onion headline keep their casing, others are capitalized."""
    word = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
    seen = {w.lower(): w for w in word.findall(onion)}
    return word.sub(lambda m: seen.get(m.group(0).lower(), m.group(0)[:1].upper() + m.group(0)[1:].lower()), unfunned)


def unfun_pairs():
    cols = ["unfunned_id", "unfunned", "onion_id", "onion", "url"]
    rows = []
    for name in ("human_unique_training", "val_unique_pairs_no_leakage", "test_unique_pairs_no_leakage", "train_for_prompting"):
        frame = pd.read_csv(UNF / f"{name}.tsv", sep="\t", header=None, names=cols, quoting=3, keep_default_na=False)
        for r in frame.itertuples():
            funny, plain = r.onion.strip(), _unfun_case(r.unfunned.strip(), r.onion.strip())
            if funny.lower() == plain.lower() or not 4 <= len(funny.split()) <= 25 or BLOCK.search(funny + " " + plain):
                continue
            rows.append({"id": f"unfun-{r.onion_id}-{r.unfunned_id}", "funny": funny, "plain": plain, "group": f"unfun-{r.onion_id}"})
    return list({row["id"]: row for row in rows}.values())


def semeval_puns():
    """Pun texts with the pun word (location gold). kind = heterographic or homographic."""
    rows = []
    for kind, short in (("heterographic", "het"), ("homographic", "hom")):
        root = ET.parse(SEM / f"subtask1-{kind}-test.xml").getroot()
        tokens = {t.get("id"): [(w.get("id"), w.text or "") for w in t] for t in root}
        gold1 = dict(line.split("\t")[:2] for line in (SEM / f"subtask1-{kind}-test.gold").read_text().split("\n") if line)
        gold2 = dict(line.split("\t")[:2] for line in (SEM / f"subtask2-{kind}-test.gold").read_text().split("\n") if line)
        for text_id, word_id in gold2.items():
            if gold1.get(text_id) != "1":
                continue
            toks = tokens[text_id]
            pun = dict(toks).get(word_id.split(",")[0], "")
            text = detok(" ".join(t for _, t in toks))
            if len(pun) >= 3 and re.search(rf"\b{re.escape(pun)}\b", text, re.I) and 6 <= len(text.split()) <= 40:
                rows.append({"id": f"sem17-{text_id}", "text": text, "pun_word": pun, "kind": kind, "group": f"sem17-{text_id}"})
    return rows


def reddit_candidates(n=1800, seed=5):
    """Question-style jokes with a short body; pre-filtered mechanically, then annotated by Luna."""
    rows = json.load(open(EXT / "reddit_jokes/reddit_jokes.json"))
    seen, pool = set(), []
    for r in rows:
        title, body = (r.get("title") or "").strip(), (r.get("body") or "").strip()
        key = (re.sub(r"\W+", "", title.lower()), re.sub(r"\W+", "", body.lower()))
        if (r.get("score", 0) < 10 or not title.endswith("?") or len(title.split()) > 35 or not 3 <= len(body.split()) <= 25
                or "http" in title + body or BLOCK.search(title + " " + body) or "edit" in body.lower()[:6]
                or "[removed]" in title + body or key in seen):
            continue
        seen.add(key)
        pool.append({"id": f"reddit-{r['id']}", "setup": title, "punchline": body, "score": r["score"], "group": f"reddit-{r['id']}"})
    random.Random(seed).shuffle(pool)
    return pool[:n]


def nycc_candidates(n=700, seed=5):
    """New Yorker caption explanations (text-only: scene description + caption -> human explanation)."""
    rows = []
    for split in ("train", "validation", "test"):
        path = next(NYCC.glob(f"explanation__{split}-*.parquet"))
        table = pq.read_table(path, columns=["image_description", "image_uncanny_description", "caption_choices", "label", "instance_id"])
        for r in table.to_pylist():
            caption, expl = (r["caption_choices"] or "").strip(), (r["label"] or "").strip()
            if 3 <= len(caption.split()) <= 25 and 15 <= len(expl.split()) <= 90 and not BLOCK.search(caption + " " + expl):
                rows.append({"id": f"nycc-{r['instance_id']}", "scene": f"{r['image_description'].strip()} {r['image_uncanny_description'].strip()}",
                             "caption": caption, "explanation": expl, "group": f"nycc-{caption.lower()}"})
    random.Random(seed).shuffle(rows)
    return list({r["group"]: r for r in rows}.values())[:n]


if __name__ == "__main__":
    for name, fn in (("humicroedit_edits", humicroedit_edits), ("humicroedit_pairs", humicroedit_pairs), ("unfun_pairs", unfun_pairs),
                     ("semeval_puns", semeval_puns), ("reddit_candidates", reddit_candidates), ("nycc_candidates", nycc_candidates)):
        pool = fn()
        print(f"{name}: {len(pool)}  example: {json.dumps(pool[0], ensure_ascii=False)[:300]}")
