"""Steps 5.3 to 5.7 of TASKS.md: paired humor generation and model-based review.

Recipe (see data/RECIPE.md): for each scenario the generator writes six sentences about the SAME facts:
  H_conv, P_conv        humorous / plain, casual conversational voice, same sentence form      (minimal pair)
  H_news, P_news        humorous / plain, news-headline or encyclopedia voice                  (minimal pair)
  N_humor_topic         plain sentence that is ABOUT humor or comedy (hard negative for lexical cues)
  N_quirky              plain sentence about a surprising event, meant seriously (hard negative for "surprise")
Style (conversational vs news) is crossed with humor, which is what removes the style confound found in the audit.
A reviewer labels every sentence blind; GPT-Luna review is model-only and not independent validation.

Models are called through the headless CLI (one prompt in, text out, no tools), so output goes to files, not into chat.

  venv/bin/python -u adapter_speed/data_gen.py --stage artifacts|pilot|pilot-v2|pilot-v3|generate|validate|audit [--reviewer luna|opus]
"""
import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

CLI = str(Path.home() / ".code-puppy-venv" / "bin" / "code-puppy")
LUNA, OPUS = "gpt-6-luna", "claude-5-opus"
DATA = HERE / "data" / "gen"
ANSI = re.compile(r"\x1b\][^\x07]*\x07|\x1b\[[0-9;?]*[a-zA-Z]")
KINDS = ["H_conv", "P_conv", "H_news", "P_news", "N_humor_topic", "N_quirky"]
LABEL = {"H_conv": 1, "H_news": 1, "P_conv": 0, "P_news": 0, "N_humor_topic": 0, "N_quirky": 0}
DOMAINS = ["pets and animals", "office work", "school and exams", "cooking and food", "travel and airports",
           "smartphones and apps", "sports and fitness", "doctors and health", "money and banking", "weather",
           "dating and relationships", "commuting and public transport", "history", "space and astronomy",
           "video games", "music and bands", "movies and tv", "cars and driving", "gardening", "fashion",
           "coffee and cafes", "parenting", "shopping and supermarkets", "software and programming",
           "civic life and local government", "architecture and cities", "oceans and boats", "farming",
           "libraries and books", "hotels", "weddings", "retirement", "computers and passwords", "trains",
           "bicycles", "museums", "restaurants and waiters", "moving house", "birthday parties", "neighbors"]

GEN_PROMPT = """Create data about the communicative intent HUMOR, not about a recognizable joke format.
A humorous item is written to amuse through a specific witty, ironic, comic-exaggeration, or wordplay mechanism.
A plain item states the SAME situation and facts sincerely, with no attempt at humor. Surprise alone is not humor.

Generate {k} unrelated, harmless scenarios in domain: {domain}. No protected-group jokes, sexual content, violence, private people, or named real people. Make concrete situations, not generic advice. For each scenario return six complete sentences:
- H_conv: humorous conversational sentence about the scenario.
- P_conv: plain conversational minimal pair: preserve the exact entities, event and core facts of H_conv; same speech act and sentence form; change only the comic framing into sincere wording.
- H_news: humorous sentence about exactly the same scenario and facts, written in a compact headline/register.
- P_news: plain factual headline about that same scenario, preserving entities and core facts; same sentence form as H_news.
- N_humor_topic: plain factual sentence whose topic is comedy or a humor-related activity, but which itself is not amusing. Make it specific to THIS scenario; never reuse a stock line across scenarios.
- N_quirky: plain serious sentence about an unusual event, with no comic framing. Make the event specific to THIS scenario and distinct from every other N_quirky item.

PAIR MATCHING IS THE PRIORITY: H_conv/P_conv and H_news/P_news must describe identical events and entities. Before returning an item, check that each humorous/plain pair is still about the same thing and only the framing changed. Keep humorous and plain examples in each register. Avoid defaulting to Q&A/riddle formats or adding stock joke constructions. All six sentences in this item must be scenario-specific; do not recycle any hard-negative sentence, entity combination, or situation from another item.

Constraints:
- 8–30 words per sentence; grammatical and complete, with natural sentence-final punctuation.
- Pair length difference no greater than 15 percent; keep humorous and plain medians closely matched across the batch.
- H_conv and H_news must not contain the words joke, funny, hilarious, pun, humor, comedy, or laughter.
- Do not make humor systematically more exclamatory or interrogative; vary punctuation and syntax in both labels.
- Vary sentence structure across scenarios; no repeated template.
Return JSON only: a list of {k} objects with keys scenario, H_conv, P_conv, H_news, P_news, N_humor_topic, N_quirky. Do not include commentary."""

REVIEW_PROMPT = """Label each sentence blind for the concept HUMOR. Definition: HUMOROUS = written to be funny (a joke, pun,
witty or ironic remark, absurd or comic exaggeration). PLAIN = not written to be funny, even if surprising, quirky, or
about comedy. For each item return an object {{"id": <id>, "humorous": true|false, "unsure": true|false, "register":
"conversational"|"news"|"other"}}. Output a JSON list only, same order.
Items:
{items}"""


def ask(prompt, model, agent=None, retries=2):
    cmd = [CLI, "-p", prompt, "--model", model, "--no-tools"] + (["--agent", agent] if agent else [])
    for attempt in range(retries + 1):
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        text = ANSI.sub("", proc.stdout)
        if "AGENT RESPONSE" in text:
            return text.split("AGENT RESPONSE", 1)[1].strip()
    raise RuntimeError(f"no response from {model}: {text[-300:]}")


def parse_json_reply(raw):
    """Decode the first JSON value in a model reply, tolerating fences and surrounding prose."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    decoder = json.JSONDecoder(strict=False)
    object_fragments = []
    for index, char in enumerate(cleaned):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            object_fragments.append(value)
    if object_fragments:
        return object_fragments if len(object_fragments) > 1 else object_fragments[0]
    raise ValueError("reply contains no decodable JSON list or object")


def ask_json(prompt, model, agent=None, retries=2):
    last = None
    for _ in range(retries + 1):
        try:
            return parse_json_reply(ask(prompt, model, agent))
        except Exception as err:  # noqa: BLE001  (retry on any malformed reply)
            last = err
    raise RuntimeError(f"unparseable reply from {model}: {last}")


def parse_bool(value, field):
    """Parse explicit boolean labels; reject truthy strings such as 'false'."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{field} must be an explicit boolean, got {value!r}")


def parallel(fn, jobs, workers=6):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, jobs))


# ------------------------------------------------------------------ stages
def stage_artifacts():
    """Task 5.3: luna reads 400 existing examples and lists the artifacts that could stand in for humor."""
    from train_smollm3 import load_data_rows
    rows = load_data_rows()["train"]
    funny = rows[rows["gold"] == 1]["sentence"].sample(200, random_state=0).tolist()
    plain = rows[rows["gold"] == 0]["sentence"].sample(200, random_state=0).tolist()
    prompt = ("Below are 200 sentences labeled FUNNY and 200 labeled PLAIN from a humor dataset. Study them and list, as "
              "JSON {\"artifacts\": [{\"name\":..., \"description\":..., \"evidence\":...}]}, every surface feature that "
              "could let a classifier separate the two groups WITHOUT understanding humor (style, source, register, "
              "topic, length, punctuation, truncation, pronouns, vocabulary, formatting). Be specific and rank by "
              "how strong you think each is. Then add a key \"recommendations\" with 5 concrete rules for building a "
              "better dataset.\n\nFUNNY:\n" + "\n".join(f"- {s}" for s in funny) + "\n\nPLAIN:\n"
              + "\n".join(f"- {s}" for s in plain))
    out = ask_json(prompt, LUNA, agent="concept-data-luna")
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "artifacts_luna.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    artifacts = out.get("artifacts", []) if isinstance(out, dict) else out
    if not isinstance(artifacts, list):
        raise ValueError("artifact audit must be a list or an object containing an 'artifacts' list")
    markdown = ["# GPT-Luna audit of humor-label shortcuts", "",
                "Model-only review of 200 funny and 200 plain training examples; not independent ground truth.", ""]
    for index, artifact in enumerate(artifacts, 1):
        if not isinstance(artifact, dict):
            continue
        name = artifact.get("name", f"Shortcut {index}")
        markdown.extend([f"## {name}", "", str(artifact.get("description", "")), ""])
        evidence = artifact.get("evidence", [])
        if evidence:
            markdown.append("Evidence examples:")
            markdown.extend(f"- {item}" for item in evidence)
            markdown.append("")
    recommendations = out.get("recommendations") if isinstance(out, dict) else None
    if recommendations:
        markdown.extend(["## Recommendations", ""])
        markdown.extend(f"- {item}" for item in recommendations)
    audit_path = HERE / "results" / "data_audit.md"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text("\n".join(markdown).rstrip() + "\n")
    print("saved model audit with", len(artifacts), "shortcut categories")


def generate(domains, calls_per_domain, k, tag):
    jobs = [(d, i) for d in domains for i in range(calls_per_domain)]

    def run(job):
        domain, i = job
        path = DATA / f"{tag}_{domains.index(domain):02d}_{i}.json"
        if path.exists():
            return len(json.loads(path.read_text()))
        items = ask_json(GEN_PROMPT.format(domain=domain, k=k), LUNA, agent="concept-data-luna")
        for it in items:
            it["domain"] = domain
        path.write_text(json.dumps(items, indent=1))
        return len(items)
    DATA.mkdir(parents=True, exist_ok=True)
    counts = parallel(run, jobs)
    print(f"{tag}: {sum(counts)} scenarios from {len(jobs)} calls", flush=True)


def flatten(tag):
    rows, seen = [], set()
    for path in sorted(DATA.glob(f"{tag}_[0-9][0-9]_*.json")):
        for sid, it in enumerate(json.loads(path.read_text())):
            for kind in KINDS:
                s = str(it.get(kind, "")).strip()
                key = re.sub(r"\W+", " ", s.lower()).strip()
                if s and key not in seen:
                    seen.add(key)
                    rows.append({"id": f"{path.stem}_{sid}_{kind}", "scenario": f"{path.stem}_{sid}", "kind": kind,
                                 "sentence": s, "label": LABEL[kind], "domain": it.get("domain")})
    return rows


def stage_validate(tag, per_call=12, reviewer=LUNA):
    """Second model labels every sentence blind; keep items where it agrees with the intended label."""
    rows = flatten(tag)
    batches = [rows[i:i + per_call] for i in range(0, len(rows), per_call)]

    def run(job):
        index, batch = job
        reviewer_tag = "luna" if reviewer == LUNA else "opus"
        cache = DATA / f"{tag}_{reviewer_tag}_review_{index:03d}.json"
        legacy_luna_cache = DATA / f"{tag}_review_{index:03d}.json"
        if not cache.exists() and reviewer == LUNA and legacy_luna_cache.exists():
            cache = legacy_luna_cache
        if cache.exists():
            cached = json.loads(cache.read_text())
            expected = {row["id"] for row in batch}
            if expected.issubset(cached):
                return cached
        verdicts = {}
        for start in range(0, len(batch), 3):
            chunk = batch[start:start + 3]
            items = "\n".join(f'{r["id"]}\t{r["sentence"]}' for r in chunk)
            prompt = REVIEW_PROMPT.format(items=items) + (
                "\nReturn one JSON object per input line, in the same order. "
                "Preserve each id verbatim. No markdown or commentary."
            )
            agent = "concept-data-luna" if reviewer == LUNA else "concept-judge-opus"
            res = ask_json(prompt, reviewer, agent=agent)
            if isinstance(res, dict):
                res = [res]
            if not isinstance(res, list):
                raise ValueError(f"review batch {index}, chunk {start // 3} returned an unsupported JSON value")
            entries = [entry for entry in res if isinstance(entry, dict)]
            if len(entries) != len(chunk):
                raise ValueError(f"review batch {index}, chunk {start // 3}: expected {len(chunk)} labels, got {len(entries)}")
            for row, entry in zip(chunk, entries):
                entry["id"] = row["id"]
                verdicts[row["id"]] = entry
        cache.write_text(json.dumps(verdicts, indent=2))
        return verdicts
    verdicts = {}
    jobs = list(enumerate(batches))
    for part in parallel(run, jobs, workers=4):
        verdicts.update(part)
    kept, decisions = [], []
    stats = {"n": len(rows), "missing": 0, "unsure": 0, "disagree": 0, "agree": 0,
             "reviewer": reviewer, "review_type": "model-only; not independent ground truth"}
    for row in rows:
        verdict = verdicts.get(row["id"])
        decision = {**row, "reviewer": reviewer}
        if verdict is None:
            stats["missing"] += 1
            decision["review_decision"] = "missing"
        else:
            predicted = parse_bool(verdict.get("humorous"), "humorous")
            unsure = parse_bool(verdict.get("unsure"), "unsure")
            decision.update({"reviewer_humorous": predicted, "reviewer_unsure": unsure,
                             "reviewer_register": verdict.get("register"),
                             "reviewer_rationale": verdict.get("rationale")})
            if unsure:
                stats["unsure"] += 1
                decision["review_decision"] = "unsure"
            elif predicted != bool(row["label"]):
                stats["disagree"] += 1
                decision["review_decision"] = "disagree"
            else:
                stats["agree"] += 1
                decision["review_decision"] = "agree"
                decision["register"] = verdict.get("register")
                kept.append(row)
        decisions.append(decision)
    stats["kept"] = len(kept)
    stats["agreement_rate"] = round(stats["agree"] / max(len(rows), 1), 4)
    stats["coverage_rate"] = round((stats["agree"] + stats["disagree"]) / max(len(rows), 1), 4)
    stats["reviewed_by_kind"] = {kind: sum(1 for row in rows if row["kind"] == kind and row["id"] in verdicts) for kind in KINDS}
    stats["agree_by_kind"] = {kind: sum(1 for row in rows if row["kind"] == kind and
                                        row["id"] in verdicts and
                                        not parse_bool(verdicts[row["id"]].get("unsure"), "unsure") and
                                        parse_bool(verdicts[row["id"]].get("humorous"), "humorous") == bool(row["label"]))
                               for kind in KINDS}
    (DATA / f"{tag}_validated.jsonl").write_text("\n".join(json.dumps(row) for row in kept))
    (DATA / f"{tag}_review_decisions.jsonl").write_text("\n".join(json.dumps(row) for row in decisions))
    (DATA / f"{tag}_validation_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


def stage_audit(tag):
    """Task 5.1 applied to the new data: simple features and bag of words, cross-validated by scenario."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from data_audit import simple_features
    rows = [json.loads(line) for line in (DATA / f"{tag}_validated.jsonl").read_text().splitlines()]
    scen = sorted({r["scenario"] for r in rows})
    fold = {s: i % 5 for i, s in enumerate(scen)}
    f = np.array([fold[r["scenario"]] for r in rows])
    y = np.array([r["label"] for r in rows])
    sents = [r["sentence"] for r in rows]
    feats = simple_features(sents)
    res = {}
    for name, make in (("simple_features", lambda tr, te: (feats[tr], feats[te])),
                       ("bag_of_words", None)):
        aucs = []
        for k in range(5):
            tr, te = np.where(f != k)[0], np.where(f == k)[0]
            if make:
                a, b = make(tr, te)
                mu, sd = a.mean(0), a.std(0) + 1e-9
                a, b = (a - mu) / sd, (b - mu) / sd
            else:
                vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                a, b = vec.fit_transform([sents[i] for i in tr]), vec.transform([sents[i] for i in te])
            # A modest L2 penalty and liblinear avoid overflow on this small, separable pilot.
            model = LogisticRegression(max_iter=2000, C=0.1, solver="liblinear")
            aucs.append(roc_auc_score(y[te], model.fit(a, y[tr]).decision_function(b)))
        res[name] = round(float(np.mean(aucs)), 3)
    lens = {k: float(np.median([len(r["sentence"]) for r in rows if r["kind"] == k])) for k in KINDS}
    res["median_chars_by_kind"], res["n"] = lens, len(rows)
    res["funny_share"] = float(y.mean())
    (DATA / f"{tag}_audit.json").write_text(json.dumps(res, indent=2))
    print("audit:", json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["artifacts", "pilot", "pilot-v2", "pilot-v3", "generate", "validate", "audit"], required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--reviewer", choices=["luna", "opus"], default="luna")
    args = ap.parse_args()
    if args.stage == "artifacts":
        stage_artifacts()
    elif args.stage == "pilot":
        generate(DOMAINS[:6], 1, 6, "pilot")
        stage_validate("pilot", reviewer=OPUS)
        stage_audit("pilot")
    elif args.stage == "pilot-v2":
        # Repaired v4 pilot: one scenario per model call prevents duplicated hard negatives within a batch.
        # Keep it small and mechanically screen before Luna review; Luna review is not independent validation.
        tag = "pilot_v4"
        generate(DOMAINS[:20], 1, 1, tag)
        sys.path.insert(0, str(HERE / "data"))
        from preflight import main as preflight_main
        sys.argv = [sys.argv[0], tag]
        preflight_main()
        stage_validate(tag, reviewer=LUNA)
        stage_audit(tag)
    elif args.stage == "pilot-v3":
        # One scenario per call ensures hard negatives are not repeated within a multi-item response.
        tag = "pilot_v4"
        generate(DOMAINS[:20], 1, 1, tag)
        sys.path.insert(0, str(HERE / "data"))
        from preflight import main as preflight_main
        sys.argv = [sys.argv[0], tag]
        preflight_main()
        stage_validate(tag, reviewer=LUNA)
        stage_audit(tag)
    elif args.stage == "generate":
        generate(DOMAINS, 2, 8, "full")
    elif args.stage == "validate":
        reviewer = LUNA if args.reviewer == "luna" else OPUS
        stage_validate(args.tag or "full", reviewer=reviewer)
    else:
        stage_audit(args.tag or "full")


if __name__ == "__main__":
    main()
