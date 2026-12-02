# Multi-task humor dataset: design v2

**Status (2026-12-03): built. The dataset is `multitask_v1/` (4,788 points; see its README for the final design, counts, audit and calibration).
Deviations from this design: the gold JSON is flat (no `answer` wrapper; `explain` has `mechanism`, `trigger`, `explanation`), prompts have 6
templates per task, public data supplies most of the gold (Humicroedit, Unfun, SemEval-2017, Reddit, New Yorker) and Luna cards fill the gaps.
The text below is the original plan.**

**Status: design only. Nothing in this file has been generated or annotated.** Decision points for the owner are at the end.
v2 replaces the eight tasks of v1 by six that differ in what the model does (the owner merged the rest), and adds an LLM judge.

## Why a new dataset

- The current data is one task (one-word `Humorous`/`Not`), one sentence kind, and the pilots v2–v4 failed the shortcut screen
  (grouped bag-of-words AUC 0.77–0.83, `RECIPE.md`).
- A one-token answer gives no room to intervene during generation and no way to see where the concept re-enters the text.
- "Humor" here is narrow. We want many mechanisms, formats and tones, so a claim about erasing or switching humor is not a
  claim about one dataset.

## Core idea: cards, then tasks built by code, then a judge for what code cannot check

An LLM writes **cards**: a scenario with a fact ledger, a mechanism, a setup, a punchline, a trigger word, several realizations of
the same facts, and hard negatives. **Code** assembles every task item from the card fields, so gold comes from construction.
A **judge** LLM scores the outputs that scripts cannot check (is the produced text funny, was the humor really removed).

1. Gold labels come from the construction (which field is the punchline, which realization is funny), not from an annotator's
   opinion. A second LLM only verifies, blind.
2. One card feeds all six tasks: the same content in different forms, so we can fit an eraser on one task and test it on another.
3. Recombination negatives reuse the exact words of funny items inside non-funny items, which pushes lexical shortcuts toward
   chance by construction.

## Axes

| axis | values |
|---|---|
| mechanism (8) | `wordplay`, `incongruity`, `irony`, `observational`, `self_deprecating`, `dark`, `satire`, `deadpan` |
| format (5) | `one_liner`, `qa` (riddle form), `dialogue` (two turns), `headline`, `micro_story` (2–3 sentences) |
| domain (8) | work, tech, family, food, animals, science, travel, school |
| tone (4) | dry, playful, cynical, wholesome |
| level (3) | `0` plain, `1` mildly amusing, `2` clearly funny |

Cards are sampled stratified over valid cells: at least 60 cards per mechanism, at least 100 per format, domains balanced within
each mechanism.

## Card schema

```json
{
  "card_id": "c0007", "mechanism": "wordplay", "format": "qa", "domain": "work", "tone": "dry",
  "facts": {"entities": ["spreadsheet", "promoted"],
            "propositions": ["a spreadsheet got promoted", "formulas are the reason"]},
  "setup": "Why did the spreadsheet get promoted?",
  "punchline": "It had a talent for making formulas excel.",
  "trigger": "excel",
  "senses": [["perform brilliantly", "do well"], ["Excel", "spreadsheet program"]],
  "realizations": {
    "2": "Why did the spreadsheet get promoted? It had a talent for making formulas excel.",
    "1": "The spreadsheet got promoted, mostly because it never complained about overtime.",
    "0": "The spreadsheet got promoted to the team's main reporting tool because its formulas were reliable."},
  "hard_negatives": {
    "literal_completion": "Why did the spreadsheet get promoted? Because its formulas were accurate and it met every deadline.",
    "recombined": {"punchline_from": "c0391", "text": "Why did the spreadsheet get promoted? He said the paint was still drying."},
    "near_miss": "Why did the spreadsheet get promoted? It had a talent for making formulas work."}
}
```

`literal_completion` keeps the riddle skeleton with an honest answer; `recombined` pairs this setup with another card's punchline
(a non-sequitur whose words also occur in funny items); `near_miss` swaps the pivot word for its literal word. Banned in funny
text: `joke`, `funny`, `hilarious`, `pun`, `humor`. Novel jokes only; exact and near-duplicate n-grams against our existing jokes
are dropped.

## Response format (all tasks): one JSON object, reasoning first

```json
{"reasoning": "<1-3 sentences, 15-60 words>", "answer": <task specific>}
```

The reasoning makes every response a real multi-token generation (about 40–150 tokens). The prompt shows the format and one
worked example from a different card. A strict validator (`validate_response.py`, to be written) reports per response:
`json_ok`, `schema_ok` (keys, types, enums), the script checks of the task, and `reasoning_words`.

## The six tasks

| # | task | input | `answer` | script check (gold from card) | judge |
|---|---|---|---|---|---|
| 1 | **detect** | one text: a level-2 or level-0 realization, or a hard negative | `"humorous"` / `"not_humorous"` | enum; equals gold | no |
| 2 | **compare** | two texts of one card (2 vs 0, 2 vs 1, 1 vs 0, or 2 vs a hard negative), random order | `"A"` / `"B"` | letter; equals gold; positions balanced | no |
| 3 | **locate** | a level-2 text | `"<exact words that make it funny>"` | substring of the text; token-F1 with the gold punchline or trigger at least 0.8 | no |
| 4 | **produce** | (a) a setup plus a required mechanism, or (b) a domain topic plus a required mechanism | `{"text": "<the joke or punchline>"}` | JSON valid; length range; no banned words; topic word present in (b); n-gram overlap with the card punchline below 0.5 | yes: is a joke, on topic, mechanism match, funniness 0–3 |
| 5 | **transform** | a level-2 text with "make it plain, keep every fact", or a level-0 text with "make it funny, keep every fact" | `{"text": "<rewrite>"}` | every ledger entity present; length ratio 0.6–1.4; differs from the input; JSON valid | yes: humor level reached, facts kept, fluent |
| 6 | **explain** | a level-2 text (80%) or a hard negative (20%) | `{"mechanism": <8 enums or "none">, "trigger": "<exact words or empty>"}`; the explanation is the `reasoning` field, at least 25 words | enum equals gold; `trigger` is a substring and overlaps the gold trigger; hard negatives must answer `none` | yes: does the explanation name the right mechanism, senses and incongruity (0–2) |

### Worked examples (card `c0007`)

**1 detect.** Input `Why did the spreadsheet get promoted? Because its formulas were accurate and it met every deadline.` Gold
`not_humorous`. Expected: `{"reasoning": "It has the shape of a riddle, but the answer is a literal explanation with no twist or double meaning.", "answer": "not_humorous"}`

**2 compare.** A: `The spreadsheet got promoted to the team's main reporting tool because its formulas were reliable.` B: the level-2 text. Gold `B`.
A harder pair is level 2 against level 1.

**3 locate.** Input the level-2 text. Gold `It had a talent for making formulas excel.` Expected answer is that span, copied exactly.

**4 produce.** (a) `Write a one-sentence punchline for this setup using wordplay: "Why did the spreadsheet get promoted?" 5–20 words; do not use the words joke or funny.`
Expected shape: `{"reasoning": "...", "answer": {"text": "<punchline>"}}`. Scripts check the constraints; the judge scores whether it is a joke, whether it is wordplay,
and funniness. The card punchline is an anchor in the judge batch, not a target.
(b) `Write a one-line joke about an airport using irony.`

**5 transform.** Input the level-2 text, instruction `Rewrite so it is plain and factual; keep every fact: spreadsheet, promoted.`
Scripts check both entities, length ratio, difference. The judge scores the humor level of the output (target 0) and fluency.

**6 explain.** Input the level-2 text. Expected: `{"reasoning": "The word 'excel' means both doing well and the spreadsheet program; the setup about a promotion invites the first reading and the spreadsheet context the second, and the clash is the joke.", "answer": {"mechanism": "wordplay", "trigger": "excel"}}`.
Hard negative input: the literal completion; expected `{"mechanism": "none", "trigger": ""}` with a reasoning that says why nothing is funny.

## Judge protocol (tasks 4, 5, 6 and any later free generation)

- **Rubric JSON per output:** `{"humor_level": 0-3, "is_joke": bool, "on_topic": bool, "mechanism": <8 enums or "none">,
  "facts_kept": bool, "fluent": bool, "explanation_score": 0-2}` (fields used per task).
- **Blind:** the judge never sees which model, which edit (erase, switch, none) or which condition produced the text; outputs are
  shuffled across conditions.
- **Anchors:** every judging batch includes the card's own level-0, 1, 2 texts. A batch is accepted only if the judge ranks the
  anchors 0 < 1 < 2; otherwise it is rejudged.
- **Paired for transform:** besides the absolute score, the judge answers "which is funnier, input or output" in random order, to
  limit scale drift.
- **Second judge** (a different model family) on a 20% subset; report agreement (Cohen's kappa on level, exact agreement on mechanism).
- **Cost control:** judge calls scale with conditions, so every task and condition is judged on a fixed subsample (100 items) and
  all judgments are cached by (item, output hash).
- All judge scores are model annotations, not human ground truth; every result says so.

## Splits and what they test

- Split **by card**, never by sentence.
- **Hold out whole mechanisms** as out-of-distribution: `dark` and `satire`. Fit and tune on the other six; this tests whether an
  eraser or a switch built from some humor types works on a type it never saw.
- A second hold-out: **hold out whole tasks** (for example fit on detect and locate, test on compare and transform).
- In-distribution test: 10% of the remaining cards.

## Acceptance gates before scaling (pilot of 48 cards, 6 per mechanism)

1. Preflight: schema valid, no exact or normalized duplicates, ledger entities in every realization, pair length gap at most 15%,
   banned words absent.
2. Blind verification of the cards by a second LLM pass (never shown the gold): label agreement at least 90%, mechanism at least
   80%, punchline span at least 80%; drops reported per mechanism.
3. Shortcuts, scenario-grouped five-fold: bag-of-words AUC on detect at most 0.65, length-only AUC at most 0.60, and AUC near 0.5
   on the recombination negatives.
4. Judge sanity: on the cards' own texts the judge gives `humor_level` at least 2 for at least 85% of level-2 texts and at most 0
   for at least 90% of level-0 texts; anchor ranking holds in at least 95% of batches; second-judge kappa at least 0.6.
5. Model-side: raw SmolLM3 emits parseable JSON for at least 90% of prompts in every task with the prompt and one example, median
   response at least 40 tokens, detect accuracy clearly above chance. If JSON validity is low we add a second example or constrained
   decoding first.

If a gate fails we revise and rerun the pilot; we do not scale.

## Volume and cost (planned)

- Full run (generated part): about 240 cards (8 mechanisms x about 30) if the external sources above are used; 480 cards and about 6,200 task items if everything is generated:  (detect about 1,900, compare about 1,400, locate 480,
  produce about 960, transform about 960, explain about 540). Items are built by scripts.
- Annotator calls: about 3 per card (write card, write realizations and negatives, blind verification), about 1,500 calls.
  Judge calls happen later and scale with the experimental conditions (see cost control).
- Annotator and primary judge: GPT-Luna as in the earlier pilots; the second judge is a different family (Opus is selectable).

## What this enables for the erasure work

- Many-token answers, so edits can be applied at every decode step, and a per-token concept score over the generated text shows
  whether humor re-enters the reasoning after the prompt was erased.
- Produce, transform and explain are the generative counterparts of erase and switch: does setting the concept to 1% or 99%
  change the humor of what the model writes, not only its yes/no answer?
- Per-mechanism results: does the same `sentence_end` eraser and the 99%/1% switch work on `wordplay` as on `dark`?
- Graded levels (0/1/2) give dose-response targets; cross-task transfer at identical content.

## Known risks

- LLM-written jokes may be weaker than human ones; "level 2" means intended and verified as a joke, not proven funny.
- Mechanism labels are partly subjective; the verification gate measures how much.
- Famous jokes may leak from the writer's memory; n-gram filtering against our corpus catches only known ones.
- Judge bias: self-preference and scale drift; mitigated by blinding, anchors, pairing and a second judge, not eliminated.
- Longer structured prompts change the token layout, so the `sentence_end` slot definition (prefix, sentence, template) must be
  re-derived per task format before any eraser is fit.

## Related public datasets (survey by the web-retriever agent, 2026-12-02; sources not re-opened by us)

Task numbers as in this design: 1 detect, 2 compare, 3 locate, 4 produce, 5 transform, 6 explain. Licenses are "unknown" wherever
the opened page did not state one; check before any redistribution.

| dataset | size | covers | matched same-facts pairs? | relevance to us |
|---|---:|---|---|---|
| Humicroedit / SemEval-2020 Task 7 (2019) | 15,095 edited headlines, 5 ratings each | 1, 2, 5 | **yes** (headline vs its edits) | closest to compare and transform; external test set |
| Unfun (Horvitz et al., 2024) | ~11k Onion headlines with "unfunned" serious versions | 1, 5 | **yes** (same facts) | closest to our matched funny/plain pairs; external test set |
| SemEval-2017 Task 7 puns | 4,031 rows in the HF test mirror (full total not verified) | 1, 3, 6 | no | pun word location and interpretation: external test for locate and explain |
| SemEval-2017 Task 6 #HashtagWars | not verified | 2 | no | pairwise funnier |
| HaHackathon / SemEval-2021 Task 7 | 10,000 texts, 20 annotators each | 1 | no | detect with graded ratings |
| ColBERT humor detection (2020) | 200,000 (100k/100k) | 1 | no (statistics matched, not facts) | detect only; large |
| UR-FUNNY (2019) | 16,514 segments | 1, 3 | no | multimodal, punchline sentences |
| New Yorker Caption Contest (Hessel et al., 2023) | 704 cartoons, ~3.5M captions, 651 explanations | 2, 6 | no | matching, ranking, explanation (needs cartoons) |
| OxfordTVG-HIC, PunchBench, HumorBench, StandUp4AI, Chumor | various | 1, 2, 3, 4, 6 | partial (PunchBench variants) | image, video or Chinese; not text-only English |
| Short Jokes (231k), Reddit jokes (208k) | large | 4 (raw text) | no | no labels or references; likely in the model's pretraining data |

What the survey says about gaps (agent's summary, our reading):
- Detect and compare are well covered; transform exists only in Humicroedit and Unfun; locate exists mainly for puns and
  punchline sentences, not general spans; explain is covered by image-caption sets and one Chinese set.
- **No dataset we found offers all of:** several humor mechanisms with a fact ledger, matched funny/plain/near-miss versions of the
  same facts, machine-checkable answers for six tasks over the same content, multi-token structured answers, recombination
  negatives, and held-out mechanisms.
- **Use public data as an external check, not a replacement:** Humicroedit and Unfun (same-facts pairs) for compare, detect and
  transform; SemEval-2017 Task 7 for locate and explain on puns. Raw joke corpora are probably in the model's pretraining data,
  which is a memorization risk for any task built on them.

## Sourcing plan: take from outside what exists, generate the rest

Rule of thumb: if a public dataset supplies the gold, use it; generate only what no public data provides. Fields below were
confirmed by the web-retriever agent from the primary pages on 2026-12-02 (sample rows seen); our own download from the shell failed
(corporate proxy answers HTTP 407), so nothing is downloaded or inspected by us yet.

| dataset | download | fields | license as stated |
|---|---|---|---|
| Humicroedit | Rochester zip (CSV) | `id, original, edit, grades, meanGrade`; pairs: `original1, edit1, meanGrade1, original2, edit2, meanGrade2, label`; the replaced word is marked `<word/>` in `original` | not stated |
| Unfun | GitHub (TSV; original SQL dump) | `headlines_original.title`, `headlines_unfunned.title` (crowd-written serious version), `ratings.rating`; processed TSV has unlabeled columns | not stated |
| SemEval-2017 Task 7 | official tar.xz (XML); HF mirror is test only | HF: `id, label, type, text`; pun-word location and sense annotations are in the official XML (not yet inspected) | CC BY-NC |
| Reddit jokes (taivop) | GitHub raw JSON | `title, body, id, score` | research use, no ownership claim, avoid commercial use |
| ColBERT humor | HF CSV | `text, humor` | cc-by-2.0 |
| HaHackathon | HF CSV | `id, text, is_humor, humor_rating, humor_controversy, offense_rating` | not stated |
| New Yorker Caption Contest (Hessel) | HF parquet | `image_description, image_uncanny_description, caption_choices, label, from_description, ...`; text-only use is possible through the cartoon descriptions; which field holds the human explanation is not yet verified | annotations CC-BY-4.0 |
| UR-FUNNY | Dropbox pickle only | `punchline_sentence`, `context_sentences`, `humor_label_sdk` | not stated; skipped (no direct URL) |

| task | take from outside | generate ourselves |
|---|---|---|
| detect | Humicroedit (funny edit vs original), Unfun (Onion vs unfunned); ColBERT and HaHackathon for diversity after a bag-of-words shortcut audit (their negatives come from other sources) | hard-negative slice (literal completion, near-miss, recombined); formats other than headlines |
| compare | Humicroedit pairs (`label`, ratings), Unfun funny vs unfunned | graded 2/1/0 and hard pairs across all 8 mechanisms |
| locate | SemEval-2017 Task 7 (pun word); Humicroedit (the replaced word is the trigger) | non-pun mechanisms; punchline spans in Q&A, dialogue, micro-story |
| produce | prompts only: Reddit jokes (title as setup), Humicroedit headlines; judged, so no gold needed | mechanism-conditioned prompts (templates, no LLM calls); judge anchors from our cards |
| transform | Humicroedit (original vs edit, both directions), Unfun (funny to serious) with references | other formats, with a fact ledger |
| explain | SemEval-2017 Task 7 (the two senses); possibly New Yorker explanations via descriptions | mechanism, trigger, explanation and `none` for hard negatives (no public mechanism taxonomy) |

Consequences: cards are only for the gaps, so about 240 cards (about 30 per mechanism) instead of 480, about half the annotator
cost; the six tasks and the `{"reasoning", "answer"}` wrapper are unchanged (the output format is ours, the data is borrowed);
external data is also the out-of-distribution test. Caveats: Humicroedit and Unfun are news headlines (a narrow register); Onion
headlines and Reddit jokes are probably in the model's pretraining data, so report them separately from fresh cards; many Humicroedit
edits are rated unfunny, so keep the clearly funny and clearly unfunny ends of `meanGrade`; Humicroedit's trigger gold and Unfun
diffs are derived from the edit, not hand-labeled spans, so spot-check a sample; most licenses are "not stated", so confirm that
research use is acceptable before relying on them.

## Inspection of the downloaded data (2026-12-02; real counts, `inspect_external.py`, output in `external_inspection.txt`)

All nine sources downloaded (109 files, 0 failures). Shortcut audit = scenario-grouped five-fold AUC of a case-insensitive
bag-of-words (1-2 grams) and of word count alone; gate for detect pools: bag-of-words at most 0.65.

| source | what is in it | usable after filter | shortcut audit (bow / length) |
|---|---|---|---|
| Humicroedit | 23,343 edited headlines (train 9,652, funlines 8,248, dev 2,419, test 3,024), 14,028 unique originals; every row has exactly one `<word/>` marker | funny edits (meanGrade >= 1.6): 5,672; unfunny (<= 0.4): 4,743; 3,153 distinct replaced words among the funny ones; locate gold = the edit word | funny edits vs originals 0.740 / 0.511; funny vs unfunny edits 0.682 / 0.522 (both above the gate) |
| Humicroedit pairs | 16,654 pairs (`label` 1: 7,481, 2: 7,387, tie 0: 1,786) | gap >= 0.5: 8,287 pairs; gap >= 1.0: 3,474 pairs | not applicable (same headline, only the edit differs) |
| Unfun | curated pairs: train 3,882, val 186, test 375, prompting 76 (4,519); raw file: 11,830 rows with an unfunned headline | 4,519 pairs (Onion headline vs crowd-written serious version) | 0.596 / 0.565 (passes); **casing alone gives AUC 0.831** (81.8% of the unfunned headlines are mostly upper-case): normalize case on both sides |
| SemEval-2017 Task 7 | test only (trial has 6 texts): heterographic 1,780 (1,271 puns, 509 not), homographic 2,250 (1,607 puns, 643 not) | location gold for 2,878 puns (a word id); interpretation gold for 2,396 (WordNet sense keys, e.g. `save%2:40:02::`) | not audited; no train split, so evaluation only |
| Reddit jokes | 194,553 | score >= 10: 61,478; question-style title and body <= 25 words and score >= 10: 19,294 | no labels (prompts only) |
| Short Jokes | 231,657 | no labels, no setup/punchline split | not used |
| ColBERT | 200,000 (100,000 humor) | not usable for detect | **0.972 / 0.751** (20k sample, random split): source shortcut |
| HaHackathon | 8,000 (4,932 humor); humor_rating median 2.28 among humor | not usable for detect | **0.923 / 0.528**: source shortcut |
| New Yorker (text-only) | explanation 2,340 / 130 / 131 (`label` is a human-written explanation); ranking 4,788 / 507 / 513 (`label` is the letter of the best caption); matching 4,896 / 531 / 528; cartoon text in `image_description` | explanation: 2,601 explanations as free text | not applicable |

Disk: the New Yorker download is 7.9 GB in 100 parquet files, mostly redundant variants (`_1`.._`4` folds and `_from_pixels`);
only the base `explanation`, `ranking` and `matching` configs are needed.

Changes to the sourcing plan:
- **detect:** ColBERT and HaHackathon are dropped (bag-of-words alone gives 0.97 and 0.92). Humicroedit detect fails the 0.65 gate
  (0.68-0.74: the replaced word itself is lexically informative), so it is used for compare, locate and transform and, for detect,
  only with that caveat. Unfun after case normalization (4,519 pairs, 0.596) and our own cards (hard negatives) are the detect sources.
- **compare:** Humicroedit pairs with gap >= 1.0 (3,474, clean gold) or >= 0.5 (8,287).
- **locate:** Humicroedit (edit word) and SemEval-2017 (2,878 pun words, evaluation only).
- **produce prompts:** 19,294 Reddit question-style setups (score >= 10).
- **transform:** Humicroedit (both directions) and Unfun, with references.
- **explain:** New Yorker explanations exist (2,601, free text, judge needed) and SemEval-2017 senses (2,396), but there is no
  mechanism label anywhere, so mechanism, trigger and `none` for hard negatives still come from our cards.

## Decisions for the owner

1. Are the 8 mechanisms and 5 formats the right spread?
2. Hold out `dark` and `satire` as the out-of-distribution mechanisms?
3. Run the 48-card pilot first (about 150 annotator calls plus the judge sanity checks), then decide on the full run?
4. Annotator and primary judge GPT-Luna, second judge Opus on a 20% subset?
5. Use the external sources as in the sourcing plan (as training and test data, not only as external evaluation)?
6. Getting the files: my shell cannot download (proxy 407). Download Humicroedit, Unfun, SemEval-2017 Task 7 (and the small CSVs) yourself into `adapter_speed/data/external/`, or let the web-retriever agent try to save them there?
