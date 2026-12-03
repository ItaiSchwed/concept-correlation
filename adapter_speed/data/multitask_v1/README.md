# Multi-task humor benchmark v1

4,788 data points, six tasks, about 800 each. Every data point is one ready-to-use prompt (one of 6 templates of its task, filled with
the specific example), the gold JSON the model is expected to return **without the `reasoning` key** (the prompt asks the model to
write `reasoning` first), and the metadata needed to check or analyse the answer. Raw downloads in `../external/` are untouched.

| task | n | gold JSON | sources (n) |
|---|---:|---|---|
| `detect` | 800 | `{"label": "humorous" \| "not_humorous"}` | cards 400, Humicroedit 200, Unfun 200 |
| `compare` | 800 | `{"funnier": "A" \| "B"}` | Humicroedit 400, cards 250, Unfun 150 |
| `locate` | 800 | `{"span": "<exact words from the text>"}` | Humicroedit 300, SemEval-2017 300, cards 200 |
| `produce` | 789 | `{"text": "<the real punchline>"}` | cards 417, Reddit jokes 372 |
| `transform` | 800 | `{"text": "<the reference rewrite>"}` | Humicroedit 300, Unfun 250, cards 250 |
| `explain` | 799 | `{"mechanism", "trigger", "explanation"}` | cards 399, New Yorker 250, SemEval-2017 150 |

Mechanisms: wordplay, incongruity, irony, observational, self_deprecating, dark, satire, deadpan (explain adds `none`).

## Files and fields

`{task}.jsonl`, one JSON object per line; `report.json` is the audit. Build code is in `../build/`.

```json
{"id": "locate-0308", "task": "locate", "template_id": 3,
 "prompt": "<the complete prompt, including the answer-format instruction>",
 "gold": {"span": "Environmentalist"},
 "inputs": {"text": "Environmentalist: expert in computer operating systems."},
 "meta": {"source": "semeval", "pun_type": "heterographic", "group": "sem17-het_41", "split": "train"}}
```

- `prompt`: a single user message; zero-shot; 6 templates per task (`template_id` 0-5, balanced within each source).
- `gold`: exactly the keys the model must return besides `reasoning`.
- `inputs`: the raw material the prompt was rendered from.
- `meta` (task-specific extras): `source`; `group` (siblings share it; split by group); `split` = train / dev / test (hash of group,
  70/10/20) or **ood** (cards of the held-out mechanisms dark and satire); `mechanism`, `format`, `domain`, `tone`, `card_id` for cards;
  `grade` (Humicroedit mean rating) and `edit` / `replaced`; `gap` and `difficulty` (compare); `pun_type`, `sense_a`, `sense_b`
  (explain, SemEval); `keep_words` and `direction` (transform); `max_words`, `mechanism`, `score` (produce); `kind` (what a detect
  negative is: level0, literal_completion, near_miss, recombined, unfunned, original headline); `gold_source`.
- Compare positions are exactly balanced (A funnier in 50.1%).

Scoring without an LLM: `../build/score.py` (`score(item, reply_text)`): JSON validity, exact schema (`reasoning` plus the gold
keys), correctness for detect, compare, locate (short span that contains the gold span) and explain (mechanism), and constraint
checks for produce (length, banned words) and transform (kept facts, length ratio, differs). Whether produced or rewritten text is
actually funny needs a judge; `f1_to_real_joke` and `f1_to_reference` measure distance to the real data.

## How each task was built

- **detect**: cards (funny text vs verified hard negatives: literal completion, near-miss, recombined punchline, plain version; riddle
  and dialogue cards only get same-skeleton negatives), Unfun (Onion headline vs crowd-written serious version, case-normalized,
  length-matched), Humicroedit (funny edits, rating >= 1.6, vs original headlines).
- **compare**: Humicroedit pairs of the same headline with different edits (gap 1.0 or more = easy, 0.5-1.0 = medium), Unfun
  funny vs unfunned, cards (level 2 vs plain, vs mild, vs near-miss/literal = hard); card and Unfun pairs are length-matched.
- **locate**: the replaced word of a funny Humicroedit edit; the pun word of SemEval-2017 puns; the verified trigger of a card.
  About 30% of the gold spans end the text, so a "last word" baseline cannot win.
- **produce**: setup to the real punchline; Reddit jokes (clean, a genuine joke, rated >= 2 by Luna, wordplay capped) and cards.
- **transform**: both directions (to_plain, to_funny, balanced) with the real counterpart as reference; the facts to keep are the
  shared content words (cards: the entities).
- **explain**: SemEval-2017 puns (Luna writes the senses and explanation, a second blind pass checks them), New Yorker captions
  (human-written explanation; Luna gives mechanism and trigger), cards (Luna-written explanation) and 10% `none` items (verified
  plain texts with a template explanation).

Annotation by Luna (GPT-6-luna) was used for: writing the cards, blind verification of every card text, Reddit and New Yorker
annotation, SemEval explanations and their check, and blind verification of the Unfun pairs. These are **model annotations, not human
ground truth**. Items were kept only if the blind verdict agreed with how the item was built.

## Calibration

Shortcut audit (scenario-grouped five-fold AUC; chance = 0.5):

| check | value |
|---|---|
| detect, bag-of-words / word count / casing, all sources | 0.628 / 0.504 / 0.515 (gate 0.65) |
| detect, bag-of-words by source: cards / Humicroedit / Unfun | 0.694 / 0.575 / 0.512 |
| detect, word count by source: cards / Humicroedit / Unfun | 0.510 / 0.390 (length predicts the label, inverted: 0.61) / 0.516 |
| compare, word-count difference predicts the answer | 0.552 |
| locate, gold span is the last word | 29.5% |
| label balance: detect 50% humorous; compare A 50.1%; transform to_plain 50.4% | balanced |
| duplicates within a task, structural problems | 0, 0 |

Card verification (blind Luna on all 873 usable cards): the funny text is judged humorous 76.6% of the time; the intended mechanism
is recovered 68.3% of the time (deadpan 7 of 35, observational 33 of 83: weak) and the trigger 63.8%; plain version judged plain
74.0%, literal completion 89.2%, near-miss only 28.7%, recombined only 34.4% (so only the verified ones are in the data).

Raw SmolLM3 (float32, greedy, zero-shot, 60 prompts per task; `../../results/data_baseline_v1.json`):

| task | valid JSON | exact schema | correct | reference point |
|---|---:|---:|---:|---|
| detect | 100% | 100% | 58% | answers "humorous" 75% of the time; cards 47%, Humicroedit 67%, Unfun 73% |
| compare | 100% | 100% | 63% | answers "B" 65%; Humicroedit 43%, cards 84%, Unfun 82% |
| locate | 95% | 88% | 27% | span contains the gold in 78% of replies; last-word baseline 29.5% |
| produce | 100% | 100% | 82% | constraints only; mean F1 to the real joke 0.15, no copies |
| transform | 97% | 97% | 47% | constraints only; kept-fact coverage 0.87, F1 to reference 0.45 |
| explain | 100% | 100% | 33% | mechanism; answers "wordplay" 83%; always-wordplay would score 34% |

Median reply length is 48-101 new tokens, so every task is a real multi-token generation.

## Luna judge (reusable)

`adapter_speed/luna_judge.py` scores any set of model replies against the gold with Luna: 1 = same, 0.5 = almost the same with a crucial miss
(key information left out, too broad), 0 = not good (produce: a different joke is fine if it follows the rules; transform: different wording is
fine if the goal is reached and the facts kept). One tag per condition, every tag judged on the same 30 items per task
(`results/luna_judge_ids.json`, stratified by source), judgments cached per (rubric, gold, reply) under `results/luna_judge/<tag>.json`.

```
venv/bin/python -u adapter_speed/luna_judge.py judge  --replies <file> --tag <condition>
venv/bin/python     adapter_speed/luna_judge.py report --tags raw,<condition>      # paired change vs the first tag
```

Raw SmolLM3 on the 30 items per task (mean score): detect 0.63, compare 0.67, locate 0.45, produce 0.48, transform 0.67, explain 0.17 (mean 0.51).
Luna agrees with the scripted correctness on all 60 detect/compare items; it is stricter than the script on produce (script 0.87: the script
ignores the requested style) and explain, and gives half credit to too-broad locate spans. Controls on the same items: gold submitted as the reply
scores 1.00 on every task; another item's gold scores 0.00 (locate, produce), 0.02 (explain), 0.17 (transform), and chance on detect/compare (0.53, 0.55).
With n = 30 the standard error of a task mean is about 0.08.

## Caveats

- Cards are LLM-written and mildly funny; "humorous" means intended and verified as a joke, not proven funny.
- Mechanism labels are noisy (68% blind agreement) and deadpan and observational are weakest. Wordplay is 36% of produce and 34% of explain.
- Humicroedit, Unfun, New Yorker captions and Reddit jokes are probably in the model's pretraining data; compare results by `source`.
- In the Humicroedit part of detect the edited headlines differ in length from the originals (word-count AUC 0.39, i.e. 0.61 inverted); the card part has the highest
  bag-of-words AUC (0.694). Use `source` to analyse them separately.
- Humicroedit and Unfun are news headlines (a narrow register); only a keyword blocklist was used to drop crude or violent items, so some
  remain.
- The baseline uses 60 prompts per task (about +-6 points). Locate correctness is strict (short span containing the gold).
- Licenses: Humicroedit and Unfun not stated, SemEval-2017 CC BY-NC, Reddit jokes research use only, New Yorker annotations CC-BY-4.0.
  This is a research artifact; check terms before redistributing.

## Paired produce set (added 2026-12-04, not part of the 4,788)

`produce_pairs.jsonl` (302 rows = 151 pairs, benchmark schema) with the raw Luna batches `produce_instruction_pairs_{pilot,part2..part5}.jsonl`. Each pair is one setup asked once for a funny punchline (the benchmark's own produce template and
`STYLE` phrase, `meta.condition = humor_instruction`, `meta.label = 1`) and once for a plain literal continuation (neutral twin of the same template, `neutral_instruction`, label 0, `meta.mechanism = none`). `meta.pair_id` groups the two rows;
`meta.split` is `fit` (121 pairs, rendered in all six templates by `global_erase.pair_rows`) or `eval` (30 pairs, 60 rows, one template each). Purpose: produce has no humorous item, so the humor is only in the instruction; this set gives the instruction a contrast
for the shared eraser bank (Finding 31). Luna wrote 160 pairs; 9 dropped (mechanism outside the benchmark's eight); annotation is model-only (Luna judged each output humorous/plain, coherent, clean; agreed with the intended label on every kept row).
No digits in either arm; word counts 16.5 vs 16.0 on average; a bag-of-words probe on the output text separates the arms at AUC 0.98 (register differs by construction). `max_words` uses the benchmark's rule (1.6 x the longer output, 12-40).
Build: `venv/bin/python adapter_speed/data/build/produce_pairs.py` (validates, re-renders prompts, writes `produce_pairs.jsonl`).

## Rebuild

```
venv/bin/python adapter_speed/data/build/build_cards.py --stage generate|verify [--set a|b|c]
venv/bin/python adapter_speed/data/build/annotate.py --stage reddit|nycc|semeval|unfun|unfun2
venv/bin/python adapter_speed/data/build/assemble.py && venv/bin/python adapter_speed/data/build/audit.py
venv/bin/python adapter_speed/data/build/baseline.py --per-task 60
```
The merged Luna outputs (`../build/gen/cards_v3*.json`, `annotated_*.json`) make the assembly deterministic (seed 2026); the per-call chunk caches are local and gitignored.
