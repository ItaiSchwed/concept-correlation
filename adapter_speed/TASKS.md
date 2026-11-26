# Task list: switching a semantic concept on and off

**End goal.** A way to switch any semantic concept on and off inside an LLM, with a claim that holds beyond one
dataset. The closed-form linear eraser is the working tool; the trained autoencoder is not required. Humor on
SmolLM3 is the first concept and the test bed.

Conventions: every model run uses float32, true greedy decoding and MPS (Findings 10 and 11). Every step ends with
a short entry in `FINDINGS.md` and a commit. Order is fixed: finish step N before starting step N+1, except where a
task says it can overlap.

---

## Step 1: finish the gate and the AE numbers

| # | Task | Output | Done when |
|---|---|---|---|
| 1.1 | Wait for the gate to finish layers 10 and 5 | `results/erase_clean_gate.json` | File exists with all 7 layers |
| 1.2 | Read the gate table: list every layer and position whose fresh-probe AUC is more than 0.07 from 0.5 | table in `FINDINGS.md` | Failing positions named per layer |
| 1.3 | Test the held-out-leak explanation at layer 20: fresh-probe AUC on sentences the eraser was fit on, against held-out sentences | two numbers | Confirms or rejects "exact on fit data, leaks on new data" |
| 1.4 | If confirmed, refit with the 9,000 train+eval sentences and a ridge chosen on the eval split (test split untouched), then regate layers 20, 15, 10 | new erasers, new gate rows | Worst position within 0.07 of chance, or a documented reason it cannot be |
| 1.5 | If the erasers changed, rerun the all-positions rows of the model sweep at layers 20, 15, 10, 5 | updated sweep rows | New and old MCC side by side |
| 1.6 | Inspect 10 replies from each AE all-steps run | short note | We can say why valid replies drop to 64% and 0% |
| 1.7 | Bootstrap confidence intervals and a paired test against raw for every row of the clean table | table with intervals | Every difference we quote has an interval |
| 1.8 | Write the clean results and the AE table into `FINDINGS.md` and `RESEARCH_FLOW.md`; answer "is the Optuna search better?" | docs, commit | Optuna question answered in one table |

## Step 2: switch test (set the number to funny or not funny)

| # | Task | Output | Done when |
|---|---|---|---|
| 2.1 | Build the generation-free readout: the model's score for "Humorous" minus "Not" at the first answer token | function in `erase_clean.py` or a new module | Agrees with the generated first word on at least 99% of test sentences for the raw model |
| 2.2 | Compute the funny and not-funny average of the funniness number at each layer and position kind, from training states | saved table | Values for every layer in the sweep |
| 2.3 | Implement set-value adapters: replace the funniness number with a target (funny average, not-funny average, or a point in between) for the last token, and for all positions | adapter classes | Setting to the sentence's own class average leaves the answer unchanged (sanity check) |
| 2.4 | Implement the control: a random direction set to the same amount of change | control adapters | Same size of edit measured |
| 2.5 | Run the flip test at the last token, layers 35, 30, 25, 20: not-funny turned on, funny turned off | `results/switch_*.json` | Share flipped, MCC against the intended label, valid replies; control alongside |
| 2.6 | Repeat at all positions for layers 20 and 15, where last-token edits stop working | rows in the same file | Same columns as 2.5 |
| 2.7 | Dose-response: sweep the target from fully off through the raw value to fully on, using the readout from 2.1 | one curve per layer | P(Humorous) against setting, per layer |
| 2.8 | Interpret: does the answer follow the number? Is on harder than off? Write the finding | `FINDINGS.md` entry, commit | Plain statement with numbers |

## Step 3: concept-flow map plots

| # | Task | Output | Done when |
|---|---|---|---|
| 3.1 | Choose 10 example sentences: 5 funny and 5 not, mixed lengths, at least one hard case, and agree them with you | list in the repo | You have seen the sentences |
| 3.2 | Fit one humor direction per layer, for every layer, using all sentence-dependent tokens | direction per layer (small file) | 36 directions saved, with the funny-minus-not gap and spread per layer |
| 3.3 | Read map: the concept score at every layer and every token, for the 10 sentences | arrays | One layers-by-tokens array per sentence |
| 3.4 | Average read map over 200 funny and 200 not-funny test sentences, by position kind (sentence tokens, template tokens) | arrays | Funny minus not-funny per layer and position kind |
| 3.5 | Plot read maps as heatmaps, tokens on one axis, layers on the other | PNGs in `results/figures/` | Figure per sentence plus the average |
| 3.6 | Use map, cell level: remove the direction at one layer and one token and record the change in the readout from 2.1 | arrays | One array per sentence |
| 3.7 | Use map, row and column level: remove the direction at one layer for all tokens, and at one token for all layers | arrays | Row and column effects per sentence |
| 3.8 | Plot use maps next to read maps | PNGs | Side-by-side figure, same layout |
| 3.9 | Write up: where the concept is present, where it matters, where they differ | `FINDINGS.md` entry with figures, commit | A reader can follow it without our notation |

## Step 4: multi-layer erasure and longer generation

| # | Task | Output | Done when |
|---|---|---|---|
| 4.1 | Implement a wall adapter that applies the all-positions eraser at several layers at once | adapter class | Reproduces the single-layer results when given one layer |
| 4.2 | Sparse wall (layers 5, 10, ..., 35) starting at L = 10 and L = 5, all positions, with controls | rows in the sweep table | MCC with a wall against a single edit at the same layer |
| 4.3 | If the sparse wall helps, a dense wall (every layer from L); this needs erasers at more layers | extra erasers, rows | Whether more edits close the recovery |
| 4.4 | Nonlinear leftovers: after the all-positions edit at layers 10 and 5, fit a small neural-net probe on the edited states | AUC table | Linear fails and the net reads humor, or both are at chance |
| 4.5 | Which positions matter at layers 20 and 15: only template tokens, only sentence tokens, only the last k template tokens | table | Smallest set of positions that keeps the answer erased |
| 4.6 | Decision note: is a linear, multi-layer eraser enough for the end goal? | `FINDINGS.md` entry | Decision justified by 4.2 to 4.5 |
| 4.7 | Build the generation prompt sets (Continue, Rewrite, Explain, Create, Control), 100 prompts each, from test sentences | `data/generation_prompts.jsonl` | Reviewed by eye with you |
| 4.8 | Implement edits at every decode step (the new token's state gets the eraser) and check that the first token still matches the prompt-only result | adapter plus test | Matches on at least 99% |
| 4.9 | Pilot: 10 prompts per task under four conditions (no edit, off at the prompt only, off at every step, on at every step); read the outputs by eye | outputs in `results/` | Edits do not obviously break text; if they do, adjust before scaling |
| 4.10 | Set up the blind judge on `gpt-6-luna`: rubric for concept score, fluency and content preserved; calibrate on 30 items you label | judge script | Agreement with your labels is reported |
| 4.11 | Full run: 5 tasks, 100 prompts, four conditions, at two chosen layers | `results/generation_*.json` | All generations judged |
| 4.12 | Analysis, figure, finding: concept score, fluency and breakage per condition | `FINDINGS.md` entry, commit | Answers whether control extends to all generated text |

## Step 5: better data, then a second concept

| # | Task | Output | Done when |
|---|---|---|---|
| 5.1 | Confound audit: how well do length, punctuation and word counts alone predict the humor label? | numbers | Baseline accuracy against the real classifier |
| 5.2 | Create the data sub-agent pinned to `gpt-6-luna` and test it on 5 examples | agent file | Output matches the format |
| 5.3 | The sub-agent reads 400 existing examples and lists the artifacts that could stand in for humor | `results/data_audit.md` | List reviewed with you |
| 5.4 | Write the recipe: concept definition card, constraints (same topic, similar length), JSON format, list of domains | `data/RECIPE.md` | Another person could run it |
| 5.5 | Pilot: 100 minimal pairs and 100 hard negatives; you review 30; revise the recipe | pilot files | You are happy with the quality |
| 5.6 | Full generation, at least 1,000 pairs and 1,000 hard negatives; dedupe; a second model checks the labels | `data/humor_pairs.jsonl`, `data/humor_hard_negatives.jsonl` | Label agreement at least 90%; length and word-count baseline no better than chance |
| 5.7 | Human spot check: 100 sampled items labeled by you | agreement number | Failures fed back into the recipe |
| 5.8 | Extract states for the new data and refit erasers; transfer old to new and new to old; check damage to other concepts (sentiment, topic); model-level sweep at layers 35, 25, 20, 15 on the new test set | tables | Claim holds out of distribution, or we document where it fails |
| 5.9 | Choose the second concept with you (decision point, nothing is run until you pick) | concept card | You approve |
| 5.10 | Run 5.2 to 5.8 on the second concept, then steps 2 and 4.2 on it | tables | Same tables as for humor |
| 5.11 | Final write-up: does the "any concept" claim hold? | `FINDINGS.md` entry, commit | Plain statement with numbers |

---

## Parked (not in your list; not dropped)
Rerun of the six-model selection with true greedy decoding. It matters for the model-choice claim, not for the
concept-control goal. Say the word to schedule it.
