# Humor dataset recipe

This recipe targets **humor as communicative intent**: a sentence is humorous when it is written to amuse (for example, a joke, pun, witty or ironic remark, or comic exaggeration). Surprise, oddness, and discussion of comedy do not by themselves make a sentence humorous.

## Unit of generation

**Scenario first, wording second.** Do not ask one free-form generation to invent both the situation and its humorous/plain labels at once. First create a ledger of entities, event, and factual propositions with no labels. Then realize those fixed facts as a humorous and a plain sentence in each register. The humorous/plain versions must express the same proposition set; hard negatives must use new, scenario-specific facts rather than reusable stock templates.

Generate a concrete scenario, then write six sentences about the same entities and facts:

| Kind | Label | Required construction |
|---|---:|---|
| `H_conv` | 1 | Humorous, conversational voice |
| `P_conv` | 0 | Plain conversational minimal pair; same topic and sentence form as `H_conv` |
| `H_news` | 1 | Humorous, news-headline or encyclopedia register |
| `P_news` | 0 | Plain factual sentence in the same register and about the same scenario |
| `N_humor_topic` | 0 | Plain factual sentence about comedy/humor, not itself funny |
| `N_quirky` | 0 | Plain, serious sentence about an unusual or surprising event |

Crossing humor with both conversational and news-like registers prevents register from being a label proxy. The two negative kinds target lexical mentions of humor and surprise as shortcuts.

## Generation constraints

- Use specific, harmless scenarios across varied everyday and technical domains. Avoid private people, hateful or sexual content.
- Each sentence must be a complete 8–30-word sentence. No truncation.
- Within each minimal pair, lengths must differ by no more than 15%; report the realized pair-gap distribution.
- Keep entities and every core proposition fixed within a scenario. Change only the framing, not the subject matter. Store a short fact ledger with each scenario and verify both variants against it.
- Do not put `joke`, `funny`, `hilarious`, `pun`, or `humor` in humorous sentences.
- Avoid systematic punctuation differences between labels; vary openings and syntax.
- Emit JSON only: a list of objects with `scenario`, `H_conv`, `P_conv`, `H_news`, `P_news`, `N_humor_topic`, and `N_quirky`.

## Validation and acceptance

1. Deduplicate normalized sentence text across the entire pilot, including hard negatives; report exact/normalized collision counts. Preserve scenario IDs so splits can be grouped.
2. Have a second model label every sentence blind, using the definition above and an explicit `unsure` option. Drop disagreements and unsure items; report coverage and agreement, not just accuracy on retained items.
3. Inspect sampled pairs for topic/entity preservation, length balance, completeness, register balance, and whether the intended joke actually reads as humorous. GPT-Luna can provide the requested model-only annotation, but same-model generation/review is not independent validation or ground truth; report it explicitly and keep the pilot exploratory.
4. Split by scenario, never by sentence, to prevent sibling minimal pairs leaking across train and test. Also group near-duplicate hard negatives and prevent them crossing folds.
5. On the held-out scenario split, report AUC for simple surface features and bag-of-words alongside the intended model task. If these baselines are strong, revise the recipe before claiming humor generalization.
6. Keep generated raw items, validation decisions, and audit metrics as separate artifacts so exclusions are traceable.

## Current implementation

`data_gen.py` implements the six-sentence schema, blind reviewer annotation (GPT-Luna by default for the requested model-only workflow; Opus remains selectable), scenario-grouped audit, and pilots. `data/preflight.py` checks completeness, length, pair balance, forbidden terms, punctuation, and normalized duplicates before review. Run:

```bash
venv/bin/python -u adapter_speed/data_gen.py --stage pilot-v3
```

The pilots are pipeline checks, not approved training data. Pilot v2 repeated hard negatives; pilot v3 removed exact duplicates but had BoW AUC 0.765; pilot v4 had no duplicates but BoW AUC 0.815. Revise the fact-ledger and pair-realization procedure before scaling.
