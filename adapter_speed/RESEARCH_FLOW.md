# The humor-erasure experiment: the story so far

We wanted to find where a language model keeps its "this sentence is a joke" knowledge, and remove
it. This is how that went, in order, including the part where our best result turned out to be an
illusion. `FINDINGS.md` has the itemized list of findings and next steps.

## The goal and the setup

The model is SmolLM3-3B. We show it a sentence and ask for one word: "Humorous" or "Not". We have
10,000 labeled sentences (about a third are jokes, the rest are mostly news and Wikipedia lines),
split 7,000 train, 2,000 validation, 1,000 test.

The thing we edit is the hidden state at layer 35, the last layer, at the last token of the prompt.
That is the exact spot where the model's answer comes out: after it, there is only a normalization
and the output head. So if humor is "in the model's decision", this vector is where to look.

Saving that vector for every sentence gives a table: one row of 2,048 numbers per sentence, plus the
label. This lets us work in two modes:

- **Layer-level:** study the saved table on its own. The model is not running.
- **Model-level:** put an edit back into the running model and see what it actually answers.

## Act 1: the original idea, tested on the saved table

The starting point was a result on a different model (Qwen): a small autoencoder that squeezes the
vector into a code and rebuilds it. It is trained so that one slot of the code holds "how funny", and
the other 2,047 slots do not. Then you can set that one slot to zero, decode, and get the same vector
with the humor taken out.

Two helper classifiers shape the training. One reads only the humor slot and is rewarded for finding
humor there. The other (the adversary) reads only the remaining slots, and the autoencoder is rewarded
for fooling it.

To check it, we trained a probe on the original vectors and ran it on the edited ones. A probe on the
untouched vectors scores MCC about 0.98, so the humor is clearly there and easy to read. With the
settings copied from the Qwen run, the edited vectors still scored 0.49. Humor survived the edit.

## Act 2: plugging it into the real model

We hooked the edit into layer 35 so the model sees the modified vector while answering the 1,000 test
sentences. We read the first word of each reply. Along with MCC we track the share of valid replies,
because a model can look like it "forgot humor" when we have simply broken it into babble.

Result: no change in the answers (F1 0.832 against 0.827 for the unedited model). Applying the edit at
every generated token instead made things worse: only 60% of replies were valid. So the edit wasn't
removing the humor, and layer-level and model-level agreed on that.

## Act 3: tuning it, and the trap

The Qwen settings were a guess for a new model, so we ran an Optuna search with 40 trials. It scored
each setting by how well the adversary and the probe were fooled. The winner looked like a breakthrough:
the adversary's score dropped from 0.76 to 0.20, and the probe's score on edited vectors went to exactly
zero.

Exactly zero, with an F1 of exactly zero too, meant the probe had simply started answering "not funny" for
everything. A probe trained on original vectors can collapse like that when its inputs shift, even if
nothing was removed. So we ran a stricter check: train a **fresh probe on the edited training vectors**,
which gets a fair chance to find whatever humor is left.

| Fresh probe on the edited vectors (MCC, mean of 5 runs) | Original settings | Search winner |
|---|---|---|
| Humor still readable | 0.978 | 0.979 |

Nothing had been removed. The search had optimized scores that a weak adversary and a probe frozen on
the originals can be fooled on, not the thing we cared about. While reading the training code we also
found that two of the search's settings did nothing at all. The winner also reconstructed vectors about
twice as badly as the original recipe.

## Act 4: the linear solution that worked

The autoencoder is linear, so its "set the humor slot to zero" edit is, at the end, just one matrix
multiply plus an offset. That suggested a different question. Instead of asking whether training can find
a good edit of that form, is there a way to just compute the best one?

For removing linear information about a binary label there is: a closed-form method called LEACE. The
recipe is short.

1. **Make one funniness number per sentence.** Fit a linear regression that predicts the label from the
   2,048 numbers. Its output is one number per sentence. On our data it separates jokes from non-jokes
   almost perfectly (AUC 0.999). It plays the same role as the autoencoder's humor slot, but it is
   computed directly.
2. **Measure how much each of the 2,048 numbers moves with it.** That is a fixed list of 2,048 slopes.
3. **Subtract it.** From each vector, take away the part explained by the funniness number.

Nothing left in the edited vector correlates with the funniness number, and since that number is the best
linear predictor of the label, no linear reader can recover the label from it. Everything is fitted on
train vectors only, and test vectors go through the same fixed edit.

A toy example makes it concrete. Four sentences, two numbers each:

| Sentence | Vector | Label |
|---|---|---|
| A | (4, 3) | joke |
| B | (6, 5) | joke |
| C | (2, 3) | not |
| D | (4, 5) | not |

The humor is hidden in the difference x1 − x2, which is +1 for both jokes and −1 for both non-jokes.
The funniness number comes out as +0.5 for A and B and −0.5 for C and D, and the slopes are (2, 0).
Subtracting gives A = (3, 3), B = (5, 5), C = (3, 3), D = (5, 5). A joke and a non-joke are now the
same point.

On our real data this erases linear information completely: a fresh linear probe on the edited test
vectors is at chance (AUC about 0.5), and the edit changes the vectors by about 13% of their length.
It also damages the vectors less than any autoencoder we trained, with no training at all. So the
autoencoder's architecture was never the problem. Our training recipe was.

Two limits to keep in mind. It only removes what a linear reader can find: a small neural net can still
read humor from the edited vectors at every layer we tried. And it matters because of where we edit.
At layer 35 only a rescale and a matrix multiply follow, which are linear, so an eraser of linear
information should be enough to affect the answer.

## Act 5: testing it in the real model, layer by layer

We ran the same edit inside the model at layers 35, 33, 30, 25, 20, 15, 10 and 5 (each fitted on that
layer's own training vectors). For each layer we also ran a control that removes just as much of the
vector's variance, but from directions unrelated to humor. That is how we tell "the humor is gone"
from "we broke the model".

| Edit at layer | Valid replies | MCC, humor erased | MCC, same-size unrelated edit |
|---|---|---|---|
| no edit | 99.6% | 0.76 | not applicable |
| 35 | 100% | **0.06** | 0.81 |
| 30 | 99.5% | **0.12** | 0.74 |
| 25 | 99.7% | **0.14** | 0.77 |
| 20 | 99% | 0.38 | 0.80 |
| 15, 10, 5 | 99.6% | 0.73 | not run |

From layer 35 down to 25 the model's answers stop following the humor of the sentence, replies stay
valid, and it still says "Humorous" about 28% to 30% of the time. The same-size unrelated edit does not
do this, so it is the humor, not the damage. Applying the edit at every generated token also works at
layer 35, unlike the autoencoder. At layer 20 the effect is partial, and at layer 15 and below the model
answers as well as before.

**Could the signal be leaking back in through the other tokens?** So far we edited only the last prompt
token, and later layers can attend to the untouched sentence tokens. To check, we repeated the whole sweep
editing every prompt position that depends on the sentence (the last token keeps its own edit; the others get
an edit fitted on pooled per-token states, where one funniness number explains about 69% of the label variance).

| Edit at layer | MCC, last token only | MCC, all positions | MCC, same-size unrelated edit, all positions |
|---|---|---|---|
| 35 | 0.06 | 0.04 | not run (nothing can change at the last layer) |
| 30 | 0.12 | 0.05 | 0.77 |
| 25 | 0.14 | 0.11 | 0.76 |
| 20 | 0.38 | 0.37 | 0.80 |
| 15 | 0.73 | 0.66 | not run |
| 10 | 0.74 | 0.65 | not run |
| 5 | 0.73 | 0.73 | not run |

On its face, editing every position barely changed anything. But that test turned out not to be clean, and
checking why uncovered two problems that affect everything in this section.

## Act 6: the checks that undercut Act 5

To find out why the effect fades with depth, we ran two diagnostics that use probes but no generation.

**Was the all-positions edit complete?** We applied it to saved states and fitted a fresh linear probe per kind
of position. The last token was erased (AUC about 0.5), but the five template tokens after the sentence were
untouched (AUC still 0.998), and the sentence tokens were only partly erased (0.69 to 0.79). The pooled edit
is dominated by the many sentence tokens and misses the template tokens, which sit right next to the answering
position. So "editing every position" did not erase the places the last token is most likely to re-read.

**Where does humor come back?** With the edit at layer 30, 20, 15 or 10, a linear probe on the last token reads
humor again at AUC 0.99+ one layer later. At layer 30 that happens even though the model's answer stays erased,
so readable humor is not the same as humor the model uses.

Those checks also exposed two problems:

- **The erasure is fragile.** The signal being removed is huge, so being off by about 2% leaves a readable
  remainder. States from left-padded batches (used inside the model) differ from right-padded ones (used to fit the
  erasers) by 1.5% of their norm in bf16, and the edit leaves a probe AUC of 0.6 to 0.8 at the edited layer. In float32
  the difference is 0.0004%.
- **Our "greedy" decoding was sampling.** SmolLM3's own generation config (temperature 0.6, top-p 0.95)
  silently overrides ours. Running the raw model twice agreed on the first word only 82% to 86% of the time. With
  greedy forced on the model it is 100%. So the "noise" we saw was sampling.

Those early numbers showed the scale of the effect, but the precise layer boundary needed the clean rerun that follows: greedy decoding, float32 inference, and separate erasers for the last token, each template position and sentence tokens.

## Act 7: more fit data helped some positions, not the gate

We tested whether the leakage at layer 20 was mostly a small-sample problem. A fresh probe on 2,000 sentences used to fit the eraser puts the worst position at AUC 0.557; on the held-out eval sentences it is 0.658. That supports the finite-sample explanation, though the fit-set value is a two-fold grouped diagnostic, not an independent test estimate.

We chose the covariance ridge on eval (1.0 won a near-tie), refit on train+eval, then tested on the untouched 1,000 sentences. More data helped some positions, hurt others, and none of the seven layers met the pre-set requirement that every position be within 0.07 AUC of chance. Worst test AUCs are 0.624 at L35, 0.607 at L30, 0.649 at L25, 0.706 at L20, 0.719 at L15, 0.641 at L10, and 0.600 at L5. The new erasers are saved as `artifacts/smollm3_layer_sweep/clean_erasers_v2.pt`; the gate and refit details are in `FINDINGS.md` Finding 12.

The greedy model-level rerun is complete. All v2 rows have 100% valid replies; the complete position-by-layer table is in `FINDINGS.md` Finding 12. All-position edits improve the behavioral erasure at L20 and L15 (MCC -0.025 and 0.123 versus 0.516 and 0.809 last-token-only), have a smaller effect at L10 (0.656 versus 0.817), and no effect at L5 (both 0.817).

In parallel, we built a balanced-register pilot: 36 scenarios, with two humorous/plain minimal pairs and two hard negatives per scenario. Blind review retained 207 of 216 sentences (95.8%; nine marked unsure, no disagreements among retained items). The pilot's scenario-grouped audit gives simple-feature AUC 0.797 and bag-of-words AUC 0.862. Better than the original corpus, but still far above chance: do not use this pilot as training data or claim the confound is solved. The recipe and audit are in `data/RECIPE.md` and `data/gen/`.

## Act 8: the answer follows the erased coordinate, but not as a clean switch

The fast answer readout matches the greedy model's generated first word on all 1,000 test sentences, so we can evaluate edits without generation. At L35, setting the humor coordinate to the plain mean drives the model to say "Not" almost universally; setting it to the funny mean makes it say "Humorous" almost universally—including on plain inputs. The dose sweep moves the answer from all-Not at low settings to all-Humorous at high settings, with only a weak class split near the midpoint. This is a strong effect on the output, but not a selective semantic switch.

At L30 and L25, the real-direction interventions have much larger behavioral effects than equally structured random-write controls: random-write variants retain MCC 0.81–0.83, while forcing the concept coordinate collapses or reverses the label relation. The midpoint dose is somewhat selective (MCC 0.12 at L30 and 0.19 at L25), but remains modest. L20's last-token midpoint dose is stronger: P(Humorous|funny)=0.80 versus 0.20 on plain (MCC 0.56); all-position erasure, however, drives MCC to -0.025 and all-position force-funny saturates both classes at 0.95. At L15 all-position force-funny also saturates both classes (0.94/0.96), with midpoint MCC 0.08. Full results are in `results/switch_test.json` and `results/switch_test_v2.log`.

## Act 9: a sparse wall suppresses the answer

We applied the all-position erasers at every layer from L10 through L35, then from L5 through L35. The one-layer wall smoke test matched the existing L30 adapter exactly on all 24 prompts. On the full 1,000-sentence greedy test, raw MCC is 0.820. The L10–35 wall gets MCC -0.145 with 100% valid replies, while its matched-damage control retains 0.879. Adding L5 does not improve the wall: L5–35 gets -0.026 and its control gets 0.883. The single-layer anchors are much weaker: L10 all-position MCC 0.656; L5 0.817.

This is strong evidence that composing the targeted linear edits across layers blocks the model's behavioral recovery better than a single edit, without breaking response validity. A corrected fresh-probe run captures the final physical prompt column under left padding. Across five seeds and three L2 strengths, the standardized/clipped MLP gives AUC 0.998–0.999 on both L10–35 and L5–35 wall-edited L10 states; Ridge is near chance after the walls. The wall suppresses the model's answer but leaves a nonlinear code a probe can decode. sklearn still emitted fitting warnings, so the exact capacity estimate deserves follow-up methods. The first probe used the wrong left-padding token index and is invalid. See `wall_eraser.py`, `wall_probe.py`, `results/wall_model.json`, `results/wall_probe_stable.json`, and `results/wall_probe_replicates.json`.

## Act 10: the strict version of "erase a layer", and the indexing trap

Findings 9 and 15 edited most positions with a shared body map plus twelve template-offset maps. That is a partial-position
edit. We fixed the definition: a layer is erased only if every token position gets its own independently fitted map, and
the endpoint is the MCC of the first-answer-token decision for single layers and layer combinations, against a
random-direction control. Estimator: rank-one, centered class-mean projection per (layer, slot), fit on 6,672 train
sentences; prompts above 116 tokens (4.7% of test) are excluded rather than left partly edited.

The first version keyed maps by left token index. Single-layer MCC at L35–L10 was 0.39–0.54 from a raw 0.835, apparently
a partial erasure, in conflict with the earlier last-token L35 result (MCC 0.01). A last-token-only, end-aligned check
at L35 separated the two possible causes: rank-one gives -0.114, a LEACE-like estimator 0.094, so the estimator was not
the cause. The prompt is `prefix(71) + sentence + template(12)`; the template and the readout token float to a different
left index per sentence length, so left-indexed maps mix them with sentence tokens.

Keying the template by offset from the end (`end_aligned`) moves every layer in L35–L15 to chance (-0.10 to 0.08)
with the random-direction control at 0.83–0.85. Keying the sentence from the end as well (`sentence_end`) changes
nothing beyond 0.13; keying everything from the end (`all_end`) additionally "erases" L10 and L5, but a generation check
shows 7–14% of its outputs are not an answer at those layers (against 100% valid for `end_aligned`), so that drop is
damage. L10 stays at 0.60 and L5 at 0.82 under the sound keyings. One layer in L35–L15 is already at chance and
stacking layers adds nothing measurable.

`sentence_end` is now the baseline eraser for a full layer. Details and tables: `FINDINGS_STRICT_ERASURE.md`
(Findings 24–25). Open at this point: the edits are linear, and Findings 13–14 found an MLP still reads humor after the
earlier walls; the same check for `sentence_end` is next, as are per-layer, per-slot maps for all 36 layers.

## Act 11: where the concept flows, and what the edit leaves behind

With `sentence_end` as the baseline we fit one eraser per layer and token slot (36 x 116) and made two maps. The read map
(held-out AUC of each cell's own direction) is high almost everywhere in the template from L5 up. The use map (erase one cell,
record the readout change) is not: only the readout token (L35-L20), the `<|im_end|>` token (peak 2.75 at L15) and the newline
after `assistant` (1.48 at L19) matter, and single-cell effects sum to the whole-layer effect within 7% at every layer. Depth
moves the used site from the readout token (late layers) to those template tokens (L15) and partly the sentence (L10).

The probe check on the edited states repeats Finding 14: ridge AUC falls to 0.50-0.56 at the edited layer, an MLP stays at
0.997-0.998, and linear readability returns at L35 after upstream edits (ridge 0.98-0.999) without changing the answer.
Linear erasure switches the behavior off; it does not remove the information. Tables: `FINDINGS_STRICT_ERASURE.md` (26-27).

## Act 12: the switch, strictly

Finding 17 set the erased coordinate to class means with the old shared-body erasers and found the answer rarely followed. Redone
with a map at every slot and targets calibrated to P(funny) = 1% and 99% (per-cell logistic on train), setting one whole layer
makes the answer follow the request for every test prompt at L35, L30, L25 and L20 (follow-MCC 0.999-1.000, random-direction control
within 0.03 of 0, 100% valid generated answers), and still 0.954 at L15. L10 is partial and asymmetric (0.527) and L5 does not
follow (0.112). Details: `FINDINGS_STRICT_ERASURE.md` (Finding 28).

## Act 13: the dense wall, and the first sign that the setting matters

The strict per-slot edit (Acts 10-12) was applied one layer at a time. The natural next object is the wall: the same `sentence_end` maps (36 layers x 116 slots) applied at all 36 layers in one prefill, prompt tokens only.
On the single-sentence detect prompt it erases completely: valid MCC 0.836 -> -0.055, 40.8% of answers flip against 0.6% for a random-direction wall (Finding 29). Set to calibrated 1% / 99% at every layer and slot, the answer
becomes constant and equals the setting for every prompt (P(H) 0.00 / 0.00 and 1.00 / 1.00; control 0.70 / 0.01 and 0.78 / 0.09). The random wall is not fully inert at large targets (MCC 0.69-0.76), so the claim rests on the
real-minus-control gap. This setup has one fixed prefix, one fixed suffix and the answer token inside the edited prefill.

## Act 14: the multi-task benchmark, per-(task, template) maps

The benchmark (`data/multitask_v1`: 4,788 prompts, six tasks, six templates each, JSON answers, `reasoning` first) breaks every one of those conveniences: contexts differ by task and template, and the model generates reasoning tokens before it answers.
The first port keeps the estimator and indexes slots per (task, template) (item: offset from the item end; after the item: offset from the end; instruction before the item unedited), 27,000-prompt fit pool disjoint from the evaluation items (Finding 30).
Two things come out. (1) Zeroing barely moves free generation: single layers equal raw; the sparse wall L35-L5 closes the detect gap from +0.25 to +0.08 (accuracy -8 points) and nothing else moves beyond its interval. (2) Switching works, but at
a different layer than in Act 12: L35-L20 are null and **L15 switches the answer completely in free generation** (says-"Humorous" 0.17 at 1%, 1.00 at 99%, random control inert), L10 partially, L5 weakly. The reason is mechanical: an edit at the output
of block L changes prompt K/V only for blocks above L, so a late-layer edit cannot reach generated tokens. Act 12's readout token sat inside the edited prefill and never met this.

## Act 15: one shared bank (2026-12-03/04)

Itai's requirement: one eraser per aligned token position and layer, fitted jointly on all tasks and phrasings, no task or template selector, instruction tokens included. Produce has no humorous item, so a paired set was built (same setup asked for a funny
punchline vs a plain continuation; 151 Luna-annotated pairs; the instruction is the contrast). Alignment: instruction by offset from the user-message start, item by offset from the item end, everything after the item by offset from the sequence end;
the baseline is every user token by offset from the end. Estimation from per-(slot, task, label) sums saved once, so estimators are compared offline.

What failed first: the task-averaged raw class-mean difference (`mean`) is dominated by produce, whose instruction contrast is huge (held-out per-slot AUC 0.96-0.98 on produce, 0.54-0.59 on the five item-humor tasks at L20). Averaging **unit** per-task
directions (`unit`) lifts the others to 0.57-0.63, and the task-specific upper bound (`own`) is only 0.01-0.02 higher: the tasks' directions at a slot largely agree, so the shared direction is not what limits separability; per-slot item-humor
signal is weak everywhere. Structured alignment beats the whole-user-from-the-end baseline in separability at every layer.

How we found out it does not erase: generation runs against random-direction controls (Finding 31). The dense wall changes 10% of detect answers against 3% for control and moves the detect gap by 0.04; the sparse wall and singles are at control level. The per-template bank of Act 14
closed the same gap at the same kind of wall by 0.17. Not a clean comparison (fit size, 36 vs 30 context groups, calibration differ), and the `user_end` baseline, worst on separability, is the best shared variant on zeroing (gap +0.13), so separability does not rank layouts the way the
edit does. Pending when this was written: Luna humor levels of produce and transform outputs, and the switching group (dense, sparse, L15, L10, real vs control).

Open, ordered by what would separate the explanations: (a) a prompt-side readout with the answer token inside the edited prefill (isolates "the directions do not work" from "generated tokens recompute humor from the cleaned cache"; cheap);
(b) per-(task, template) `own` directions as an upper bound inside the same shared pipeline (isolates context dependence from fit size); (c) a context-adaptive direction instead of a frozen one (a gated mixture of context directions, or an
input-dependent direction such as the gradient of the model's own humor readout); (d) a nonlinear erasure objective, since an MLP still reads humor after every linear edit (Findings 14, 27).

## Where we are

- Strict layer erasure (a map at every token position): with the template keyed from the end, one layer in L35–L15 takes MCC from 0.84 to chance at 100% valid answers; L10 reaches 0.60 and L5 0.82. `sentence_end` indexing is the baseline (Findings 24–25, `FINDINGS_STRICT_ERASURE.md`).
- The position ablation localizes the L20 answer dependence to the shared 12-token template suffix: suffix-only MCC -0.014, body-only 0.817. The last five suffix tokens nearly suffice (0.046); one or three do not (~0.51). At L15, the effect is distributed: only full all-position editing gets MCC down to 0.126.
- A sparse L10–35 wall drives behavior to near chance (MCC -0.145) while matched controls preserve it (0.879); adding L5 is unnecessary.
- The 100%-valid responses show the wall is not simply making the model emit invalid output.
- The corrected nonlinear probe finds MLP AUC 0.998–0.999 after both walls across five seeds and three L2 strengths, despite near-chance Ridge after erasure; behavior is suppressed but nonlinear information is decodable.
- Three revised humor-data pilots (v2–v4) are not accepted for training: scenario-grouped BoW AUC is 0.834, 0.765 and 0.815. v2 had repeated hard negatives; v3/v4 preflight found none, but bag-of-words shortcuts remain substantial. GPT-Luna generated and reviewed these items, so the 98%+ agreement is not independent validation. Full data generation is blocked; see Finding 23 and `data/RECIPE.md`.
- The initial generation pilot scored near zero for humor; GPT-Luna annotated 30 blind items (within-model agreement with the existing 350-item Luna run: 93% humor, 77% fluency, 50% preservation; not independent calibration). The chat-formatted v3c pilot produced fluent outputs (150 ratings; no empty outputs or cap hits), but intervention separation was weak: humor means 1.06/4 raw, 0.86 wall-off, 0.92 set-funny. A paired prompt-mode pilot (n=10/task) found humorous vs neutral instruction scores 1.57 vs 0.33 raw. The larger paired run is now complete: 900 GPT-Luna ratings; humorous-vs-neutral raw difference +1.22 (95% paired bootstrap CI 1.08–1.35); wall changes humor by -0.16 under humorous prompts, set-funny by -0.07 (CI includes zero for set-funny). See Findings 21–22 and `results/generation_prompt_mode_*_v2*`. Model-only ratings, so don't present as human calibration.
- The coordinate set-value experiment moves behavior, but the L20 last-token midpoint is the clearest selective on-like result; all-position forcing tends to saturate both classes.

## Where the code is

- Saving the vectors, the autoencoder and its layer-level tests: `train_smollm3.py`
- The 40-trial search and the fresh-probe check of it: `search_smollm3_ae.py`, `eval_ae_isolation.py`
- The closed-form edit: `leace_baseline.py`
- The layer-by-layer test in the model, with controls: `erase_sweep.py`; the all-positions version:
  `erase_all_positions.py`; the two diagnostics of Act 6: `erase_recovery.py`
- Running an edit inside the model: `fast_adapter.py`
- The strict switch test (calibrated 1%/99%): `layer_token_switch.py`
- Per-layer, per-slot maps, read/use heatmaps and single-sentence plots: `flow_cells.py`; probes on edited states: `layer_token_probe.py`
- Strict per-position layer erasure, four indexing schemes, single and combined layers: `layer_token_eraser.py`; the
  last-token estimator check: `diag_last_token_estimator.py`; valid-response share under generation: `layer_token_validity.py`
- Dense wall (all 36 layers, single sentence): `dense_wall.py`, `dense_wall_switch.py`
- Multi-task benchmark, per-(task, template) bank: `multitask_prompts.py`, `multitask_erase.py`, `multitask_report.py`; judge: `luna_judge.py`
- Paired produce data: `data/build/produce_pairs.py`; shared bank: `global_erase.py` (fit, estimators, slots), `global_diagnose.py` (held-out slot AUC), `global_run.py` (zeroing, switching), `global_report.py` (tables)
- Full list of findings and next steps: `FINDINGS.md`, `FINDINGS_STRICT_ERASURE.md` (Findings 24-31)


## Act 16: the dense per-template teacher and the contextual-eraser plan (2026-12-04)

The shared bank failed to switch (all 16 conditions: says-"Humorous" 0.75-0.91 against raw 0.81; Finding 31). Itai's proposal for the way out: stop training an adversary, use dense erasers whose labels have already proved themselves as a teacher, and learn one network from (token state, layer) to the eraser, with the edit kept as an exact rank-one projection.
Before distilling anything the teacher had to exist on the benchmark; only the single-sentence dense wall had been run. The dense per-(task, template) wall (36 layers, same bank as Finding 30) closes the detect gap +0.25 -> +0.05 with its random control at +0.24 (Finding 32), switches to 0.94 says-"Humorous" at 99% but only to 0.35 at 1%, the control is not inert at large targets,
and on the 41 detect items of template 5 even the teacher's 1% setting leaves 0.98. The student (attention over a per-layer dictionary of teacher directions; variants layer-only / state / state + position) is designed in `CONTEXTUAL_ERASER.md`; its module is written, the training and evaluation stages are not.
