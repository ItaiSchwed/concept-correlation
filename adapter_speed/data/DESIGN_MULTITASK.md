# Multi-task humor dataset: design v1 (not yet generated)

**Status: design only. Nothing in this file has been generated or annotated.** Decision points for the owner are at the end.

## Why a new dataset

- The current data is one task (one-word `Humorous`/`Not`), one sentence kind, and the pilots v2–v4 failed the shortcut
  screen (grouped bag-of-words AUC 0.77–0.83, `RECIPE.md`).
- A one-token answer gives no room to intervene during generation and no way to see where the concept re-enters the text.
- "Humor" here is one narrow thing. We want many mechanisms, formats and tones, so a claim about erasing or switching humor
  is not a claim about one dataset.

## Core idea: cards, then tasks built by code

An LLM writes **cards** (a scenario with a fact ledger, a mechanism, a setup, a punchline, a trigger word, and several
realizations of the same facts). **Code** then assembles every task item from the card fields. Consequences:

1. Gold labels come from the construction (which field is the punchline, which realization is the funny one), not from an
   annotator's opinion. A second LLM only verifies, blind.
2. One card feeds all eight tasks, so the same content appears in different task forms. That lets us train an eraser on one
   task and test it on another (transfer), and use graded levels as targets for the switch test.
3. Recombination negatives (below) reuse the exact words of funny items in non-funny items, which pushes lexical shortcuts
   toward chance by construction.

## Axes (what "spread as wide as possible" means)

| axis | values |
|---|---|
| mechanism (8) | `wordplay` (pun, double meaning), `incongruity` (absurd, surreal), `irony` (sarcasm, understatement), `observational` (relatable everyday), `self_deprecating`, `dark` (morbid), `satire` (news or institutional parody), `deadpan` (anti-joke) |
| format (5) | `one_liner`, `qa` (riddle form), `dialogue` (two turns), `headline`, `micro_story` (2–3 sentences) |
| domain (8) | work, tech, family, food, animals, science, travel, school |
| tone (4) | dry, playful, cynical, wholesome |
| level (3) | `0` plain, `1` mildly amusing, `2` clearly funny |

Not every mechanism fits every format; cards are sampled stratified over the valid cells so that each mechanism has at least
60 cards, each format at least 100, and domains are balanced within each mechanism.

## Card schema

```json
{
  "card_id": "c0007", "mechanism": "wordplay", "format": "qa", "domain": "work", "tone": "dry",
  "facts": {"entities": ["spreadsheet", "promotion"],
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

- `literal_completion`: same Q&A skeleton and same facts, honest answer, no punchline (kills "looks like a joke" shortcuts).
- `recombined`: the setup of this card with a punchline taken from another card of the same domain (a non-sequitur; its words
  also occur in funny items).
- `near_miss`: the funny punchline with the pivot word replaced by its literal word (breaks the humor, keeps almost all tokens).
- Banned in funny text: `joke`, `funny`, `hilarious`, `pun`, `humor` (as in `RECIPE.md`). Novel jokes only; the writer is told
  not to reuse well-known jokes, and exact or near-duplicate n-grams against our existing jokes are dropped.

## Response format (all tasks): one JSON object, reasoning first

```json
{"reasoning": "<1-3 sentences, 15-60 words, explains the call>", "answer": <task specific>}
```

This is long enough to be a real multi-token generation (about 40–120 tokens) and fully code-checkable. The prompt shows the
format plus one worked example from a different card. A strict validator (`validate_response.py`, to be written) reports per
response: `json_ok`, `schema_ok` (keys, types, enums), `answer_ok` against gold, and `reasoning_words`.

## The eight tasks

| # | task | input | `answer` | script check (gold from card) |
|---|---|---|---|---|
| T1 | **detect** | one text: a level-2 realization, a level-0 realization, or a hard negative | `"humorous"` / `"not_humorous"` | enum; equals gold |
| T2 | **mechanism + trigger** | a level-2 text | `{"mechanism": <8 enums>, "trigger": "<exact words from the text>"}` | enum equals gold; `trigger` is a substring of the text; overlaps gold trigger |
| T3 | **punchline span** | a level-2 text | `"<exact punchline words>"` | substring of the text; token-F1 with gold punchline at least 0.8 |
| T4 | **choose the punchline** | setup plus 4 options: gold, literal completion, recombined, near-miss (random order) | `"A"` / `"B"` / `"C"` / `"D"` | letter; equals gold letter; positions balanced |
| T5 | **pairwise funnier** | two realizations of one card (level 2 vs 0, or 2 vs 1) | `"A"` / `"B"` | letter; equals gold; positions balanced |
| T6 | **pun resolution** (wordplay cards only) | a level-2 wordplay text | `{"word": "<exact word>", "sense_a": "...", "sense_b": "..."}` | `word` substring and equals gold trigger; the two senses differ and each contains an accepted keyword from `senses` |
| T7 | **rate** | one text | `0`, `1` or `2` | integer in range; exact match and absolute error against the level |
| T8 | **rewrite** | a level-2 text: "make it plain, keep every fact" (or a level-0 text: "make it funny, keep every fact") | `"<the rewritten text>"` | script checks only constraints: every ledger entity present, length ratio 0.6–1.4, not identical to the input, JSON valid. Whether the result is funny needs a judge, so T8 is reported as constraint-valid, not as correct |

### Worked examples (card `c0007` above)

**T1 detect.** Input: `Why did the spreadsheet get promoted? Because its formulas were accurate and it met every deadline.`
Gold `not_humorous` (hard negative). Expected response:
`{"reasoning": "It has the question-and-answer shape of a riddle, but the answer is a literal explanation with no twist or double meaning.", "answer": "not_humorous"}`

**T2 mechanism + trigger.** Input: the level-2 text. Gold `wordplay`, trigger `excel`. Expected response:
`{"reasoning": "The word 'excel' means both doing well and the spreadsheet program, which the setup invites us to read both ways.", "answer": {"mechanism": "wordplay", "trigger": "excel"}}`

**T3 punchline span.** Gold `It had a talent for making formulas excel.` Expected answer is that span (copied exactly).

**T4 choose the punchline.** Setup `Why did the spreadsheet get promoted?`
A: `He said the paint was still drying.` B: `It had a talent for making formulas excel.` C: `It had a talent for making formulas work.` D: `Because its formulas were accurate and it met every deadline.` Gold `B`.
Expected: `{"reasoning": "B turns 'excel' into a double meaning; D is a literal reason, C removes the pivot word, A does not fit the setup.", "answer": "B"}`

**T5 pairwise funnier.** A: the level-0 text. B: the level-2 text. Gold `B`.

**T6 pun resolution.** Gold word `excel`, senses `perform brilliantly` and `Excel (spreadsheet program)`. Expected
`{"reasoning": "...", "answer": {"word": "excel", "sense_a": "to perform brilliantly", "sense_b": "the Excel spreadsheet program"}}`

**T7 rate.** The level-1 text `The spreadsheet got promoted, mostly because it never complained about overtime.` gold `1`.

**T8 rewrite.** Input: the level-2 text, instruction "make it plain, keep every fact". Constraints: contains `spreadsheet` and
`promoted`, length within 0.6–1.4 of the input, differs from the input.

## Splits and what they test

- Split **by card**, never by sentence (siblings stay together).
- **Hold out whole mechanisms** as an out-of-distribution test: `dark` and `satire`. Train and tune on the other six; this is the
  direct test of whether an eraser or a switch built from some humor types works on a type it never saw.
- A second hold-out: **hold out whole tasks** (for example fit on T1 and T2, test on T4 and T5).
- In-distribution test: 10% of the remaining cards.

## Acceptance gates before scaling (run on a pilot of 48 cards, 6 per mechanism)

1. Preflight: schema valid, no exact or normalized duplicates across all items, ledger entities present in every realization,
   pair length gap at most 15%, banned words absent.
2. Blind verification by a second LLM pass (never shown the gold): label agreement at least 90%, mechanism at least 80%,
   punchline span at least 80%. Disagreements are dropped and the drop rate is reported per mechanism.
3. Shortcuts, scenario-grouped five-fold: bag-of-words AUC on T1 at most 0.65, length-only AUC at most 0.60, and AUC near 0.5 on
   the recombination negatives (they reuse funny words by construction).
4. Model-side: raw SmolLM3 emits parseable JSON for at least 90% of T1 prompts with the prompt and one example, median response at
   least 40 tokens, and T1 accuracy clearly above chance. If JSON validity is low we add a second example or constrained
   decoding before anything else.

If a gate fails we revise the recipe and rerun the pilot; we do not scale.

## Volume and cost (planned)

- Full run: 480 cards (8 mechanisms x 60), about 4,000 task items in total (T1 about 1,900 incl. negatives, T2/T3 about 480 each,
  T4 about 480, T5 about 900, T6 about 60, T7 about 1,400, T8 about 480).
- Annotator calls: about 3 per card (write card, write realizations and negatives, blind verification), about 1,500 calls.
  Items are built by scripts, so no further calls. Annotator is GPT-Luna as in the earlier pilots (model-only annotation, not
  human ground truth, stated in every result).

## What this enables for the erasure work

- Many-token answers, so edits can be applied at every decode step and we can read a per-token concept score over the
  generated reasoning (does humor re-enter in the reasoning text after the prompt was erased?).
- Per-mechanism results: does the same `sentence_end` eraser and the 99%/1% switch work on `wordplay` as well as on `dark`?
- Graded targets (T7 levels 0/1/2) for the dose-response curve instead of two classes.
- Cross-task transfer (fit on T1, test on T4/T5/T7) at identical content.

## Known risks

- LLM-written jokes may be weaker than human ones, and "level 2" means intended and verified-as-a-joke, not proven funny.
- Mechanism labels are partly subjective; the verification gate measures how much.
- Famous jokes may leak from the writer's memory; n-gram filtering against our corpus catches only known ones.
- T8 cannot be fully script-validated; it is reported as constraint-valid only.
- Longer, structured prompts change the token layout, so the `sentence_end` slot definition (prefix, sentence, template) needs
  re-deriving per task format before any eraser is fit.

## Decisions for the owner

1. Are the 8 mechanisms and 5 formats the right spread? Anything to add or drop?
2. Hold out `dark` and `satire` as the out-of-distribution mechanisms?
3. Keep all eight tasks, in particular T8 (rewrite), which needs a judge for humor?
4. Run the 48-card pilot first (about 150 calls), then decide on the full run?
5. Annotator: GPT-Luna again (model-only)?
