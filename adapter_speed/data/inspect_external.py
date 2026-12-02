"""Inspect the downloaded public humor datasets: sizes, filters, locate gold, and the shortcut audit
(grouped five-fold bag-of-words AUC and length-only AUC) for the detect-style pools.

  venv/bin/python adapter_speed/data/inspect_external.py | tee adapter_speed/data/external_inspection.txt
"""
import json
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

warnings.filterwarnings("ignore")  # numpy matmul RuntimeWarnings from the macOS BLAS
EXT = Path(__file__).resolve().parent / "external"
HUM = EXT / "humicroedit/unpacked/semeval-2020-task-7-dataset"
UNF = EXT / "unfun_paper_repo/unpacked/Getting-Serious-With-LLMs-main/datasets/unfun/unfun_processed"
SEM = EXT / "semeval2017_puns/unpacked/semeval2017_task7/data"


def shortcut_auc(texts, labels, groups=None):
    """Five-fold AUC of bag-of-words and of word count alone, grouped if groups are given."""
    texts, labels = np.asarray(texts), np.asarray(labels)
    split = (GroupKFold(5).split(texts, labels, groups) if groups is not None
             else StratifiedKFold(5, shuffle=True, random_state=0).split(texts, labels))
    bow, length = [], []
    for train, test in split:
        vec = CountVectorizer(binary=True, min_df=2, ngram_range=(1, 2))
        x_train = vec.fit_transform(texts[train])
        clf = LogisticRegression(C=0.5, max_iter=1000).fit(x_train, labels[train])
        bow.append(roc_auc_score(labels[test], clf.predict_proba(vec.transform(texts[test]))[:, 1]))
        count = np.array([[len(t.split())] for t in texts])
        lclf = LogisticRegression().fit(count[train], labels[train])
        length.append(roc_auc_score(labels[test], lclf.predict_proba(count[test])[:, 1]))
    return round(float(np.mean(bow)), 3), round(float(np.mean(length)), 3)


def humicroedit():
    print("\n=== Humicroedit (SemEval-2020 Task 7)")
    frames = []
    for name in ("train", "dev", "test", "train_funlines"):
        frame = pd.read_csv(HUM / "subtask-1" / f"{name}.csv", keep_default_na=False)
        frame["split"] = name
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["meanGrade"] = df.meanGrade.astype(float)
    marker = df.original.str.extract(r"<([^/<>]+)/>")[0]
    print("rows by split:", df.split.value_counts().to_dict(), "| rows without exactly one <word/> marker:", int(marker.isna().sum()))
    df = df[marker.notna()].copy()
    df["replaced"] = marker[marker.notna()]
    df["plain"] = [o.replace(f"<{w}/>", w) for o, w in zip(df.original, df.replaced)]
    df["edited"] = [o.replace(f"<{w}/>", e) for o, w, e in zip(df.original, df.replaced, df.edit)]
    print("meanGrade quantiles:", df.meanGrade.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
    funny, unfunny = df[df.meanGrade >= 1.6], df[df.meanGrade <= 0.4]
    print(f"clearly funny edits (meanGrade >= 1.6): {len(funny)} ({len(funny) / len(df):.1%}); clearly unfunny (<= 0.4): {len(unfunny)}; "
          f"unique original headlines: {df.plain.nunique()}; unique replaced words in funny edits: {funny.edit.nunique()}")
    print("locate gold = edit word. Example:", funny.iloc[0][["edited", "edit", "meanGrade"]].to_dict())
    originals = df.drop_duplicates("plain")
    for name, pos, neg in (("funny edits vs original headlines", funny, originals), ("funny vs unfunny edits", funny, unfunny)):
        texts = list(pos.edited) + list(neg.plain if neg is originals else neg.edited)
        labels = [1] * len(pos) + [0] * len(neg)
        groups = list(pos.plain) + list(neg.plain)
        print(f"  shortcut AUC (bow, length), grouped by headline - {name}: n={len(texts)}", shortcut_auc(texts, labels, groups))
    pairs = pd.concat([pd.read_csv(HUM / "subtask-2" / f"{n}.csv", keep_default_na=False).assign(split=n) for n in ("train", "dev", "test", "train_funlines")])
    gap = (pairs.meanGrade1.astype(float) - pairs.meanGrade2.astype(float)).abs()
    print("compare pairs:", len(pairs), "| gap >= 0.5:", int((gap >= 0.5).sum()), "| gap >= 1.0:", int((gap >= 1.0).sum()),
          "| label values:", pairs.label.value_counts().to_dict())


def unfun():
    print("\n=== Unfun (paired TSV: unfunned id, unfunned, onion id, onion, url)")
    cols = ["unfunned_id", "unfunned", "onion_id", "onion", "url"]
    frames = {n: pd.read_csv(UNF / "paired" / f"{n}.tsv", sep="\t", header=None, names=cols, quoting=3, keep_default_na=False)
              for n in ("human_unique_training", "val_unique_pairs_no_leakage", "test_unique_pairs_no_leakage", "train_for_prompting")}
    print({n: len(f) for n, f in frames.items()})
    df = frames["human_unique_training"]
    upper = (df.unfunned.str.count(r"[A-Z]") / df.unfunned.str.count(r"[A-Za-z]").clip(lower=1)).gt(0.5).mean()
    print(f"unfunned headlines mostly upper-case: {upper:.1%}; onion headlines title-case style example: {df.onion.iloc[0]!r}; unfunned: {df.unfunned.iloc[0]!r}")
    texts = list(df.onion) + list(df.unfunned)
    labels = [1] * len(df) + [0] * len(df)
    groups = list(range(len(df))) * 2
    print(f"  shortcut AUC (bow, length), grouped by pair; the bag-of-words is case-insensitive: n={len(texts)}", shortcut_auc(texts, labels, groups))
    upper_share = np.array([[sum(c.isupper() for c in t) / max(1, sum(c.isalpha() for c in t))] for t in texts])
    case_auc = roc_auc_score(labels, LogisticRegression().fit(upper_share, labels).predict_proba(upper_share)[:, 1])
    print(f"  casing alone (share of upper-case letters), AUC: {case_auc:.3f} -> normalize the case of BOTH sides before any use")
    raw = pd.read_csv(UNF.parent / "unfun_raw" / next((UNF.parent / "unfun_raw").glob("*.tsv")).name, sep="\t", header=None, names=cols, quoting=3, keep_default_na=False)
    print("raw file rows:", len(raw), "| rows with an unfunned headline:", int((raw.unfunned != "None").sum()))


def semeval2017():
    print("\n=== SemEval-2017 Task 7 puns (trial + test; no train split)")
    for split in ("trial", "test"):
        for kind in ("heterographic", "homographic"):
            tree = ET.parse(SEM / split / f"subtask1-{kind}-{split}.xml")
            texts = {t.get("id"): " ".join(w.text or "" for w in t) for t in tree.getroot()}
            gold1 = dict(l.split("\t")[:2] for l in (SEM / split / f"subtask1-{kind}-{split}.gold").read_text().split("\n") if l)
            gold2 = dict(l.split("\t")[:2] for l in (SEM / split / f"subtask2-{kind}-{split}.gold").read_text().split("\n") if l)
            gold3 = [l for l in (SEM / split / f"subtask3-{kind}-{split}.gold").read_text().split("\n") if l]
            pos = sum(v == "1" for v in gold1.values())
            print(f"  {split} {kind}: texts={len(texts)} pun={pos} not-pun={len(gold1) - pos} | location gold={len(gold2)} | interpretation gold={len(gold3)}")
    tid, wid = next(iter(gold2.items()))
    tokens = {w.get("id"): w.text for w in next(t for t in ET.parse(SEM / "test" / "subtask2-homographic-test.xml").getroot() if t.get("id") == tid)}
    print(f"  example: {texts.get(tid)!r} | pun word id {wid} -> {tokens.get(wid)!r} | interpretation line: {gold3[0][:140]!r}")


def reddit_and_short():
    print("\n=== Reddit jokes (taivop) and Short Jokes")
    df = pd.DataFrame(json.load(open(EXT / "reddit_jokes/reddit_jokes.json")))
    words = df.body.fillna("").str.split().str.len()
    print(f"reddit rows={len(df)}; score>=10: {(df.score >= 10).sum()}; score>=100: {(df.score >= 100).sum()}; title ends with '?': {df.title.str.strip().str.endswith('?').sum()}; "
          f"body <= 25 words: {(words <= 25).sum()}; question-title and short body and score>=10: "
          f"{(df.title.str.strip().str.endswith('?') & (words <= 25) & (df.score >= 10)).sum()}")
    sj = pd.read_csv(EXT / "short_jokes/shortjokes.csv")
    print("short jokes rows:", len(sj), "(no labels, no setup/punchline split)")


def labeled_sets():
    print("\n=== ColBERT and HaHackathon (single-source labels: audit the shortcuts)")
    colbert = pd.read_csv(EXT / "colbert_humor/dataset.csv")
    colbert["humor"] = colbert.humor.astype(str).str.lower().isin(["true", "1"])
    print("colbert rows:", len(colbert), "positives:", int(colbert.humor.sum()))
    sample = colbert.sample(20000, random_state=0)
    print("  shortcut AUC (bow, length), 20k sample:", shortcut_auc(sample.text.tolist(), sample.humor.astype(int).tolist()))
    hack = pd.read_csv(EXT / "hahackathon/hahackathon_train.csv")
    print("hahackathon rows:", len(hack), "humor:", int(hack.is_humor.sum()), "| humor_rating quantiles (humor only):",
          hack[hack.is_humor == 1].humor_rating.quantile([.1, .5, .9]).round(2).to_dict())
    print("  shortcut AUC (bow, length):", shortcut_auc(hack.text.tolist(), hack.is_humor.tolist()))


def newyorker():
    print("\n=== New Yorker Caption Contest (text columns only; the image column is never loaded)")
    for config in ("explanation", "ranking", "matching"):
        for split in ("train", "validation", "test"):
            parts = sorted((EXT / "newyorker_caption_contest").glob(f"{config}__{split}-*.parquet"))
            if not parts:
                print(f"  {config}/{split}: no file")
                continue
            path = parts[0]
            schema = pq.read_schema(path)
            names = [n for n in schema.names if n != "image"]
            table = pq.read_table(parts[0], columns=[n for n in names if n in ("image_description", "label", "instance_id", "caption_choices", "from_description", "contest_number")])
            row = table.slice(0, 1).to_pylist()[0]
            if split == "train":
                print(f"  {config}: columns={names}")
            print(f"  {config}/{split}: rows={table.num_rows}" + (f" | example label: {str(row.get('label'))[:160]!r}" if split == "train" else ""))
    print("  (configs with _1.._4 and _from_pixels are folds/variants of the same data)")


if __name__ == "__main__":
    humicroedit()
    unfun()
    semeval2017()
    reddit_and_short()
    labeled_sets()
    newyorker()
