# Task list: switching a semantic concept on and off

**End goal.** A way to switch any semantic concept on and off inside an LLM, with a claim that holds beyond one
dataset. We do not need the trained autoencoder specifically; the closed-form linear eraser is the working tool.
Humor on SmolLM3 is the first concept and the test bed.

Conventions: every model run uses float32 and true greedy decoding on MPS (Findings 10 and 11). Every task ends
with a short entry in `FINDINGS.md`. "Done when" is the acceptance test.

## Phase 0: finish what is running

| # | Task | Output | Done when |
|---|---|---|---|
| 0.1 | Finish the gate (fresh probe at every position, inside the model) for layers 30 to 5 | `results/erase_clean_gate.json` | Table of AUC per position per layer; layers that fail (worst AUC more than 0.07 from 0.5) are listed |
| 0.2 | If sentence tokens fail the gate, tighten their eraser (separate maps by token position, or repeat the fit on the leftover) and rerun the sweep at layers 15, 10 and 5 | updated erasers and sweep rows | The gate passes, or we document why it cannot |
| 0.3 | Clean greedy numbers for the two autoencoders (original recipe, Optuna winner), prefill and all-steps, including validity of replies | `results/erase_clean_model.json` rows `*_ae_*` | Answers "is the Optuna search better now?" in one table with the eraser as the bar |
| 0.4 | Rerun the six-model selection with true greedy decoding | `results/humor_*.json`, `humor_summary.json` | Ranking table compared with the old (sampled) one; any change in order is flagged |
| 0.5 | Bootstrap confidence intervals and a paired test against the raw model for every row of the clean table | table with intervals | Every difference we claim has an interval and a p-value |

## Phase 1: the switch (your point 1)

| # | Task | Output | Done when |
|---|---|---|---|
| 1.1 | Add a readout that does not need generation: the model's score for "Humorous" against "Not" at the first answer token | function plus raw-model check | Agrees with the generated first word on at least 99% of sentences |
| 1.2 | Set-value test. Set the one funniness number to the funny average (on) or the not-funny average (off) instead of zeroing it. Not-funny sentences turned on; funny sentences turned off. Layers 35, 30, 25, 20; last token, then all positions at 20 and 15 | `results/switch_*.json` | Share of answers that flip, with a matched control that sets a random direction to the same size |
| 1.3 | Dose-response. Sweep the setting from fully off through the raw value to fully on, in steps | one curve per layer | A smooth, monotonic curve of P(Humorous) against the setting, or a clear statement that it is not |

## Phase 2: depth, linearity and generation (your points 4 and 5)

| # | Task | Output | Done when |
|---|---|---|---|
| 2.1 | Wall of erasers. Apply one eraser at every layer from L to 35, all positions, for L = 10 and 5 | rows in the sweep table | Tells us whether the recovery at layers 10 and 5 disappears with more linear edits |
| 2.2 | Nonlinear leftovers. After the all-positions edit at layers 10 and 5, fit a small neural-net probe on the edited states | AUC table | Linear fails but the neural net reads humor: we need a stronger eraser. Both at chance: linear is enough |
| 2.3 | Which positions matter. At layers 20 and 15, edit only the template tokens, only the sentence tokens, or only the last k template tokens | table | The smallest set of positions that keeps the answer erased |
| 2.4 | Generation suite (see "Generation tasks" below), edits at every decode step | `results/generation_*.json` | For each task: concept score, fluency and content preservation under off, on and no edit |
| 2.5 | Decision note: is a linear, multi-layer eraser enough for the end goal, or do we need nonlinear? | section in `FINDINGS.md` | Decision justified by 2.1 to 2.4 |

### Generation tasks (task 2.4)
The classification prompt only tests one word. Free text needs prompts that ask for something else. Each task
has 200 prompts, each run with: no edit; off, prompt only; off, every decode step; on, every decode step.

| Task | Prompt asks the model to | What it tests |
|---|---|---|
| Continue | continue a given passage for about 100 tokens (humorous and plain passages) | does the continuation keep or lose the concept |
| Rewrite | paraphrase the sentence in its own words | does the concept survive a transformation |
| Explain | explain why the sentence is or is not funny | direct use of the concept; off should break it |
| Create | write a short paragraph about a neutral topic, no humor mentioned | switching the concept **on** from nothing |
| Control tasks | summarize or answer a factual question | collateral damage: edits must not hurt these |

Measured with a blind judge model (not our own probe, to avoid circularity): concept score 1 to 5, fluency 1 to 5,
and content preserved yes/no. Report the mean per condition and the share of replies that break (empty, repeated,
garbled).

## Phase 3: better data (your points 2 and 4)

| # | Task | Output | Done when |
|---|---|---|---|
| 3.1 | Confound audit of the current dataset: how well do length, punctuation and word counts alone predict the label? Plus a qualitative review of 400 examples by a sub-agent on `gpt-6-luna` | `results/data_audit.md` | A list of artifacts that could stand in for humor |
| 3.2 | Create the data sub-agent pinned to `gpt-6-luna`, with a written spec (concept definition, constraints, output format). Dry run on 20 examples | agent file and 20 reviewed outputs | You and I agree the outputs follow the spec |
| 3.3 | Generate minimal pairs (same topic and length, concept present or absent) and hard negatives (serious, same topic; non-jokes that look like jokes) | `data/humor_pairs.jsonl`, `data/humor_hard_negatives.jsonl` | At least 1,000 of each, deduplicated, labels agreed by a second model on at least 90%, and a length/word-count baseline no better than chance |
| 3.4 | Human spot check | 100 sampled items reviewed by you | Your agreement with the labels is reported; failures fed back into the spec |
| 3.5 | Refit and re-evaluate. Fit on old data and test on new, and the reverse; erase humor and measure damage to other concepts (sentiment, topic); rerun the sweep at the key layers | transfer table, specificity table | The claim holds out of distribution, or we document where it fails |

## Phase 4: concept-flow map (your point 3)

| # | Task | Output | Done when |
|---|---|---|---|
| 4.1 | Read map. For 10 example sentences, the concept score at every layer and token | heatmaps (layers by tokens) | Figure with the sentence tokens on one axis and layers on the other |
| 4.2 | Use map. Erase one layer and token cell at a time and record how much the answer score moves | heatmaps | Same layout as 4.1, for the same sentences |
| 4.3 | Combine both maps and write up where the concept is present and where it matters | figure and short note | One figure a reader can understand without our notation |

## Phase 5: generalize (later, not yet scheduled)
Pick a second, harder concept and run the recipe from Phase 3 end to end, then Phases 1 and 2 on it.

## Order
0.1 to 0.5 (running or fast), then 1, then 2, then 3, then 4. Phase 3 can start in parallel with Phase 2 once
the sub-agent is tested, because it is mostly writing data rather than using the GPU.
