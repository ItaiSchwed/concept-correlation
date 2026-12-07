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

**Done in strict form (2026-12-01): whole layer, every slot, calibrated 1%/99%, Finding 28 in `FINDINGS_STRICT_ERASURE.md`; rows below are the original plan.**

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
| 4.1 | Implement a wall adapter that applies the all-positions eraser at several layers at once | `wall_eraser.py` | **done**; one-layer wall matches L30 single-layer output on 24/24 smoke prompts |
| 4.2 | Sparse wall (layers 5, 10, ..., 35) starting at L = 10 and L = 5, all positions, with controls | `results/wall_model.json` | **done**; see Finding 13; L10–35 MCC -0.145, control 0.879; L5–35 MCC -0.026, control 0.883 |
| 4.3 | If the sparse wall helps, a dense wall (every layer from L); this needs erasers at more layers | extra erasers, rows | Whether more edits close the recovery |
| 4.4 | Nonlinear leftovers: after all-position wall edits, fit a small neural-net probe on edited states | `wall_probe.py`, `results/wall_probe_stable.json`, `results/wall_probe_replicates.json` | **done for L10–35 and L5–35**; corrected left-padding capture; MLP AUC means 0.9986 / 0.9992 after L10–35 / L5–35 across five seeds and three L2 strengths; nonlinear signal remains decodable |
| 4.5 | Which positions matter at layers 20 and 15: template suffix, sentence body, last k template tokens | `results/position_ablation.json` | **done**; L20 full template suffix MCC -0.014, body-only 0.817, last-5 0.046; at L15 only full template-only is partial and body/last-5 barely help |
| 4.6 | Decision note: is a linear, multi-layer eraser enough for the end goal? | `FINDINGS.md` entry | partial: wall suppresses behavior to MCC -0.145, but MLP decodes wall-edited state; nonlinear information remains |
| 4.7 | Build the generation prompt sets (Continue, Rewrite, Explain, Create, Control), 100 prompts each, from test sentences | `data/generation_prompts.jsonl` | **pilot subset done**: 10 per task, but Create leaks the humorous seed; revise before full set |
| 4.8 | Implement edits at every decode step and check first-token agreement against prompt-only edits | `generation_first_token_check.py`; `results/generation_first_token_check.json` | **done**; 40/40 exact agreement for wall-off and L20 set-funny across Continue/Rewrite/Explain/Control |
| 4.9 | Pilot: 10 prompts per task with raw, wall off prompt/every step, matched control and L20 set-funny prompt/every step; inspect outputs | `results/generation_pilot_v2*` | **done**: all valid, no obvious gibberish; matched-control sometimes injects “Not Humorous”; blind quality not judged |
| 4.10 | Annotate the blind 30-item calibration sheet with GPT-Luna; compare against the existing Luna judge run | `generation_calibrate_luna.py`; `results/generation_calibration_30_luna.json` | **done as a model-only consistency check**; exact agreement: humor 93%, fluency 77%, preservation 50%; not independent or human calibration |
| 4.11 | Compare humorous vs neutral instructions on matched sources; blind-rate and analyze paired effects | `results/generation_prompt_mode_*_v2*` | **done;** 900 GPT-Luna ratings. Raw prompt-mode effect +1.22 (95% paired bootstrap CI 1.08–1.35); wall effect under humorous instructions -0.16 (-0.28, -0.04); set-funny -0.07 (-0.19, +0.06). Small prompt-sensitive pilot effect; no full-scale run justified yet |
| 4.12 | Analyze v3c and paired prompt-mode pilots; write findings | `FINDINGS.md` Findings 21–22; `results/generation_prompt_mode_analysis_v2.json` | **done**; small wall decrement under humorous prompts, no positive set-funny effect; prompt-mode instructions dominate |

## Step 5: better data, then a second concept

| # | Task | Output | Done when |
|---|---|---|---|
| 5.1 | Confound audit: how well do length, punctuation and word counts alone predict the humor label? | numbers | Baseline accuracy against the real classifier |
| 5.2 | Create the data sub-agent pinned to `gpt-6-luna` and test it on 5 examples | agent file | Output matches the format |
| 5.3 | GPT-Luna reads 400 existing examples and lists surface artifacts that could stand in for humor | `results/data_audit.md`; `data/gen/artifacts_luna.json` | **done as model-only audit**; 14 shortcut categories: source/genre, topic/entities, news syntax, register, Q&A templates, punctuation, formatting, vocabulary, and more |
| 5.4 | Write and revise the recipe; fact-ledger first, matched humorous/plain realizations, scenario-specific hard negatives | `data/RECIPE.md`; `data/preflight.py` | **revised through pilot v4; still not accepted**. Mechanical checks pass, but scenario-grouped BoW remains high |
| 5.4a | Generate v3/v4 small pilots; run preflight, Luna review, grouped shortcut audit | `data/gen/pilot_v3*`, `data/gen/pilot_v4*` | **done; neither accepted**. v3: 7 duplicate hard negatives, BoW 0.765. v4: 20 scenarios, 120 unique sentences, 118/120 same-model label agreement, simple AUC 0.633, BoW 0.815 |
| 5.4b | Compare pilot v2–v4; decide whether to scale | `FINDINGS.md` Finding 23 | **done**; no version clears shortcut screen; full generation remains blocked; revise fact-ledger design before another pilot |
| 5.5 | Pilot: at least 100 minimal pairs and 100 hard negatives; GPT-Luna reviews all items; revise recipe from exclusions and grouped audit | `data/gen/pilot_v2*` | **done; not accepted for training**. 104 scenarios; 617/624 agree (98.9% same-model, not independent); scenario-grouped AUC 0.723 simple, 0.834 BoW; 624 normalized sentences are unique |
| 5.6 | Full generation, at least 1,000 pairs and 1,000 hard negatives; dedupe; GPT-Luna blind-checks labels | `data/humor_pairs.jsonl`, `data/humor_hard_negatives.jsonl` | **blocked**; v2–v4 BoW AUC 0.834/0.765/0.815; revise fact-ledger and matched-realization design, then show lower grouped shortcut scores before scaling |
| 5.7 | Optional independent human spot check: 100 sampled items | agreement number | Not required by current instruction; model-only dataset claims remain explicitly unvalidated by humans |
| 5.8 | Extract states for the new data and refit erasers; transfer old to new and new to old; check damage to other concepts (sentiment, topic); model-level sweep at layers 35, 25, 20, 15 on the new test set | tables | Claim holds out of distribution, or we document where it fails |
| 5.9 | Choose the second concept with you (decision point, nothing is run until you pick) | concept card | You approve |
| 5.10 | Run 5.2 to 5.8 on the second concept, then steps 2 and 4.2 on it | tables | Same tables as for humor |
| 5.11 | Final write-up: does the "any concept" claim hold? | `FINDINGS.md` entry, commit | Plain statement with numbers |

---

## Step 6: strict layer erasure, maps, nonlinear check (from 2026-11-29)

Baseline eraser: `sentence_end` indexing, one rank-one map per (layer, slot), prompts above 116 tokens excluded (Finding 24).

| # | Task | Output | Done when |
|---|---|---|---|
| 6.1 | Strict definition, four indexing schemes, single and combined layers with controls | `layer_token_eraser.py`, `results/per_token_layer_mcc*.json` | **done**, Finding 24 |
| 6.2 | Valid-response share under generation, `end_aligned` vs `all_end` | `layer_token_validity.py` | **done**, Finding 25 |
| 6.3 | Document 6.1–6.2 | `FINDINGS_STRICT_ERASURE.md`, `RESEARCH_FLOW.md` Act 10 | **done** |
| 6.4 | Fit a `sentence_end` eraser for every layer (0–35) and every slot (116) | `artifacts/per_cell_maps_sentence_end.pt` | **done**, 4,176 maps |
| 6.5 | Read map: held-out AUC of each cell's direction, layers by slots | array, PNG | **done**, Finding 26 |
| 6.6 | Use map: effect on the readout of erasing one cell, one layer (row), one slot across layers (column) | arrays, PNGs | **done**, Finding 26; 40 prompts |
| 6.7 | Nonlinear probe (ridge, MLP) on states after the `sentence_end` single-layer edits | `results/per_token_probe.json` | **done**, Finding 27 |
| 6.9 | Strict switch test: whole layer set to calibrated 1%/99% (every slot) | `layer_token_switch.py`, Finding 28 | **done**, Step 2 closed |
| 6.11 | Multi-task humor benchmark v1 built: 4,788 prompts with gold JSON, audited and baselined | `data/multitask_v1/` | **done** |
| 6.10 | Multi-task humor dataset design v2 (cards; 6 JSON tasks: detect, compare, locate, produce, transform, explain; LLM judge) | `data/DESIGN_MULTITASK.md` | **design written, awaiting owner approval; nothing generated** |
| 6.8 | Write 6.4–6.7 into `FINDINGS_STRICT_ERASURE.md` | docs, commit | **done** |

---

## Parked (not in your list; not dropped)
Rerun of the six-model selection with true greedy decoding. It matters for the model-choice claim, not for the
concept-control goal. Say the word to schedule it.

---

## Step 7: strict erasure and switching on the multi-task benchmark (from 2026-12-03)

Same estimator, layers and walls as Findings 24-28, on `data/multitask_v1`. Decisions (Itai, 2026-12-03):
item-humor axis only; every prompt token edited with its own map, prefill only, generated tokens never edited;
layers 35, 30, 25, 20, 15, 10, 5 singly and as walls; go to every layer / dense wall only after these results.
Parked until the item-axis result is read: the instruction-humor axis (humor-neutral twins of the 36 templates, rank-2 erase).
Expectation to check: a layer-L edit changes prompt K/V only above L, so generated tokens can re-read the raw cache below L (single layers may leak).

| # | Task | Output | Done when |
|---|---|---|---|
| 7.1 | Prompt anatomy per template: token span of the item, pre-item region (no edit: causal, cannot depend on the item), item region keyed by offset from the item end, post region keyed by offset from the prompt end | `multitask_erase.py` | Spans verified on all 4,788 prompts |
| 7.2 | Fit pool: funny and plain texts disjoint from the eval items, rendered in all 36 templates (transform goal and produce style decorrelated from the label; compare pairs homogeneous) | `data/multitask_v1_fit/` | Class support >= 20 at every slot, exclusions of eval items listed |
| 7.3 | Fit one rank-one map per (template, layer, slot) plus random-direction controls | `artifacts/multitask_maps.pt` | Maps for the 7 layers |
| 7.4 | Zeroing: raw; 7 singles; cumulative from L35 (30, 25, 20, 15, 10, 5); sparse walls L10-35 and L5-35; random controls; detect/compare by script on n items, locate/produce/transform/explain by Luna (`luna_judge.py`, paired vs raw), valid-JSON share | `results/multitask_zeroing.json` | Table with paired intervals |
| 7.5 | Switching: the 7 singles at calibrated 1% / 99% with control; same readouts | `results/multitask_switch.json` | Table with paired intervals |
| 7.6 | Read the tables; decide on every layer, dense wall, instruction axis | `FINDINGS_STRICT_ERASURE.md` Findings 29-30 (dense wall; per-template bank), then Step 8 | Decision recorded: dense wall run (Finding 29), instruction axis taken up as Step 8 |

**Step 7 status (2026-12-04).** 7.1-7.5 done with the per-(task, template) bank: zeroing and switching tables are in `FINDINGS_STRICT_ERASURE.md` Finding 30 (single layers L35-L20 are null in free generation by the K/V mechanism; L15 switches the
detect answer completely; the sparse wall L35-L5 closes the detect gap from +0.25 to +0.08). 7.6 (decision): the instruction axis was un-parked by Itai on 2026-12-03 and became Step 8; the dense wall on the single-sentence setup is Finding 29.
Open from 7.5: the Luna humor-level table of transform outputs under switching was never generated.

## Step 8: one shared eraser bank for all tasks and phrasings (from 2026-12-03)

Requirement (Itai): ONE eraser per aligned token position and layer, fitted jointly on all tasks and phrasings, applied to every prompt token (instruction included), no task or template selector, no mapping between task-specific erasers.
Verify by zeroing and on/off switching before any held-out-task or held-out-phrasing test. Produce is extended with paired humor / plain-instruction data (benchmark JSON schema, Luna model-only annotation).

| # | Task | Output | Status |
|---|---|---|---|
| 8.1 | Paired produce data: same setup, funny vs plain instruction, 151 pairs, JSON like the rest | `data/multitask_v1/produce_pairs.jsonl`, `data/build/produce_pairs.py` | done |
| 8.2 | Slot design: instruction from the user-message start, item from the item end, rest from the sequence end; baseline: whole user message from the end; system tokens unedited | `global_erase.py` (`SharedLayout`, `SharedSlotter`, unit-tested) | done |
| 8.3 | Joint fit on 7,452 prompts, all 36 layers, per-(slot, task, label) sums saved; estimators mean / unit / own computed offline | `artifacts/global_moments.pt` | done |
| 8.4 | Held-out slot diagnostic (AUC per slot, task, region) for all estimators and both layouts | `results/global_diagnose.md`, Finding 31 | done |
| 8.5 | Zeroing in free generation: dense wall, sparse wall, L35, L20, `user_end` baseline, random controls | `results/global_runs_unit/`, Finding 31 | done except `user_end` control |
| 8.6 | Luna humor level of produce (by instruction arm) and transform outputs per condition | `global_report.py --group zero` | running (Luna fails under concurrency; use `LUNA_WORKERS=1`) |
| 8.7 | Switching: funny / plain targets for dense, sparse, L15, L10, real vs control | `results/global_runs_unit/`, `global_report.py --group switch` | queued (16 runs, about 1.5 h) |
| 8.8 | Decide the next estimator from the zeroing + switching result (see "Next candidates") | Finding 32 | open |
| 8.9 | The three held-out generalization tests (one phrasing held out per task; whole task held out, rotating; produce + transform held out together) with leakage-safe splits | - | blocked until 8.7-8.8 pass |

**Next candidates (not started; ordered by what each separates).**
1. *Prompt-side readout.* Put the answer token inside the edited prefill (assistant prefix `{"label": "`, read the logit gap) so the readout cannot be recomputed by unedited generated tokens. Separates "the shared directions do not work" from "free generation re-derives humor". Seconds per condition.
2. *Per-(task, template) `own` directions as the upper bound inside the same pipeline* (needs moments by context group, one refit). Separates context dependence from fit size and calibration, which differ between the shared bank and Finding 30's bank.
3. *Context-adaptive direction.* A gated mixture of context directions (weights from the token state), or an input-dependent direction (gradient of the model's own humor readout w.r.t. the token state), instead of one frozen direction per slot.
4. *Nonlinear erasure objective* (Findings 14, 27: an MLP still reads humor after every linear edit): train the edit against nonlinear downstream probes with a behavior-preservation term; the old autoencoder search (Finding 1) is the cautionary precedent.

Not claimed anywhere: generalization to held-out tasks or phrasings (8.9 not run).


## Step 9: a contextual eraser distilled from a dense teacher (from 2026-12-04; full design and handoff in `CONTEXTUAL_ERASER.md`)

Itai's design: no adversary; the dense erasers are the teacher; one network maps (token state, layer) to the eraser (direction, centre, 1% / 99% targets), attention over a per-layer dictionary initialised from the teacher's maps; the edit stays an exact rank-one projection (no learned decoder).

| # | Task | Output | Status |
|---|---|---|---|
| 9.1 | Design written before any run | `CONTEXTUAL_ERASER.md` | done |
| 9.2 | Dense per-(task, template) teacher on the benchmark: fit 36 layers, calibrate, zeroing and switching vs control | Finding 32 | done: gate passed on zeroing (gap +0.25 -> +0.05), partly on switching (1%: 0.35 vs 0.3) |
| 9.3 | Student module (dictionary, model, loss) | `contextual_student.py --stage smoke` | smoke passed: forward/loss/backward for all variants |
| 9.4 | Phase A raw-state training, excluding template 5 | `contextual_student_stages.py`, `run_contextual_student.sh` | state completed 3,750 batches; loss ~8.3 -> 1.5; behavioral distillation gate failed (Finding 33) |
| 9.5 | Student wall hook, identity, evaluation of state | `contextual_student.py --stage run` | done; identity 8/8; erase/control and switching evaluated; corrected control dispatch; state does not match teacher |
| 9.6 | Finding 33, ledger; diagnose state failure before other variants | docs + diagnostics | Finding 33 recorded; actual-state direction cosine 0.289 and centre error 0.868 (n=6,912). K64->K256 nearest-atom mean cosine improves 0.526->0.672 at L35, but actual-state trained query is still much worse: test K256 as one controlled ablation before more data/query width. Defer static/state_pos/phase B. |
| 9.7 | S1 (random split) students m0 / m1 / m2, trained on all templates, shuffled batch order, offline check | `s1_student.py`, `s1_stages.py`, `s1_check_split.py` | done (Finding 34): none reproduces the teacher (m1 miss 0.78, cosine 0.52); dictionary no better than direct head |
| 9.8 | Retrain on every token (the 256 cap discarded 55%) | `s1_stages.py --tag full` | done: no change |
| 9.9 | Noise ceiling of the teacher direction; behaviour of half-data teachers | `s1_noise_ceiling.py`, `s1_half_teacher_behavior.py` | done: ceiling cosine 0.88; edit miss unusable as criterion; half teachers erase 44 to 60% |
| 9.10 | Behaviour (erase + random control) of m0 / m1 / m2 under S1 | `s1_stages.py --stage behave` (all six conditions, about one hour) | done for m1 on 2026-12-07 (row 9.16); m0 and m2 not run |
| 9.11 | Cached-state fast loop (4 layers, all prompts): data and epoch curves, capacity, does the state identify the slot, teacher-noise check, validated offline proxy | design in `S1_RANDOM_SPLIT.md` section 7 | proposed, awaiting acceptance |
| 9.12 | Splits S2 to S4 and on-policy phase B | n/a | not started (Itai: only S1 for now) |
| 9.13 | Structure of the teacher's scalars and direction, target scales, head capacity (teacher-only) | `s1_scalar_structure.py`, `s1_position_scale.py`, `s1_direction_structure.py`, `s1_pairwise_similarity.py`, `s1_target_scales.py`, `s1_head_capacity.py` | done (S1 doc sections 8, 9, 11, 13): b about 0, direction high-dimensional and keyed by (task, offset), a shared 512-wide head is capped at cosine 0.80 |
| 9.14 | Re-parametrise the edit as one vector w and one scalar beta0; explainer page | `edit_parameterization.html`, S1 doc section 10 | done; exact equivalent of the original edit (checked to 2e-15); 4.595 = ln 99 is a convention |
| 9.15 | Readout student: plain MLP that outputs exactly (w, beta0) (2 x 1024 trunk), train, offline table with half-teacher and random references | `s1_readout.py`, `s1_readout_metrics.py`, `s1_readout_stages.py`, `s1_readout_test.py` (9 unit tests) | done 2026-12-07: no improvement over the old m1 (cosine 0.527 vs 0.520, erase miss 0.816 vs 0.778). Decision (Itai): return to unit direction + three scalars |
| 9.16 | Behaviour, all six conditions, of the old m1 trained on every token (S1) | `s1_stages.py --stage behave --models m1 --tag full`, `s1_behave_summary.py` | done 2026-12-07 (Finding 35): erase gap 0.25 -> 0.15 (teacher 0.05, control 0.28); 99% ok; 1%: 400 of 400 replies invalid |
| 9.17 | Diagnose the 1% failure offline (student vs teacher 1% offsets per layer and token) | new script needed | proposed (my guess: a scale error; unverified) |
| 9.18 | Behaviour of m0 and m2 under S1 | `s1_stages.py --stage behave --models m0,m2 --tag full` | not run |
| 9.19 | Push the repository (64+ commits were ahead of origin) and back up the large artifacts | S1 doc section 18 | pushed 2026-12-07 (66 commits, `b6bf2ec..659debe`, HTTPS with the gh login; employee-ID paths scrubbed from the unpushed history first); teacher maps and erasers (up to 4.6 GB per file) still need external storage |
