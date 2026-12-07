# S1 (random split) student experiments: everything learned on 2026-12-06 and 2026-12-07

Status in one paragraph. We re-did the contextual-student experiment (Step 9) under evaluation split **S1** (random split: all tasks and all six
phrasings in both train and test), with three students (layer-only, direct head, dictionary), first on a random 256-token subset per layer and batch,
then on every token. **No student reproduces the teacher's edit**: the best (direct head, m1) has direction cosine 0.52 to the teacher and an
edit miss of 0.78 (0 = same edit, 1 = no edit). Using all tokens changed nothing. A noise check shows the teacher's direction is mostly signal
(ceiling cosine about 0.88), so the gap is real, and it shows the edit-miss metric is unusable as a success criterion (two teachers fitted on
different halves of the data have a miss of 1.10 against each other, yet each still erases 44 to 60% of the humor effect behaviourally).
**(Superseded by the update below: the behaviour of m1 has since been measured.)** Nothing here supports any claim of generalisation or of information removal
beyond the seen-phrasing S1 setting.

**Status update, 2026-12-07.** (1) The behaviour of the best student (m1, every token) is now measured (section 16): the erase closes about 40% of the humor-detection gap
(0.25 to 0.15; teacher 0.05, random control 0.28), the 99% switch works about as well as the teacher's, and the 1% switch destroys the model (all 400 replies are invalid).
(2) Teacher-only analyses (sections 8, 9, 11, 13) show that the direction is high-dimensional and set mostly by (task, offset after the item), that the three scalars reduce to two free ones
(`b` is about 0), and that a 512-wide head shared by all layers cannot exceed a direction cosine of 0.80. (3) A re-parametrisation of the edit as one vector `w` and one scalar `beta0`
(sections 10 and 12) was implemented and trained (section 14); it did not beat the old unit-direction-plus-three-scalars design, so the old design is kept (section 15).
Section 17 is the chronological log of what was tried, discussed, retracted and decided; section 18 says where everything lives, what exists only on this machine, and the push status.

## 1. Ground rules set by Itai (apply to all future work)

1. **Explain the exact design before running anything** and wait for acceptance.
2. Four evaluation splits exist; **for now only S1**:
   - S1: random split over all items (every phrasing in both train and test) <- current
   - S2: per task, one phrasing (template) held out for test, the rest in train
   - S3: five tasks in train, one task in test (new task)
   - S4: a whole task format held out (for example both generation tasks) (new task type)
3. Simple baselines before complex machinery (the first dictionary student had no baseline: a YAGNI violation, acknowledged).
4. Communication: standard data-science vocabulary without defining it (vector, OLS, covariance, probe); no baby metaphors; no specialist
   jargon (ZCA, idempotent, guardedness, span, affine, rank-one); every symbol of an equation explained in terms of what it is in the experiment.
5. One model process on the GPU at a time. Long text goes into files via the file tool, not shell heredocs.
6. **The model must not integrate fixed or frozen data per phrasing of the train set** (no per-slot, per-template or per-(task, offset) lookup tables or prototype dictionaries): it has to
   generalise, not memorise. Per-layer constants are allowed. (This retired the dictionary student and the "context identifier with stored readouts" proposal.)
7. **Everything must work on a single prompt**: no dependence on other prompts of a batch and no test-time statistics (Itai rejected the batch-statistics idea, section 15). Do not propose it again.
8. **Predict the minimum, with meaning**: every re-parametrisation is first shown as an exact equivalent of the edit (what is predicted, what is computed from the state, what the user chooses), and
   the output of the network must be exactly what was agreed (one vector and one scalar for the readout design; a unit direction and three scalars for the old design). No extra heads, bases or centre vectors without asking.
9. **Status reports while a run is going**: start values next to current values (cosine gap, reading loss, erase miss, total loss), where "now" is the mean of the last 10 logged lines and "latest" the last
   line only, plus progress and time left (`s1_train_status.py`). Plain language.

## 2. Concepts clarified (so they are not re-derived)

- **LEACE** (`leace_baseline.py`): for a binary label, regress y on x (OLS), score `s = beta . (x - mu)`, subtract `s * d` with
  `d = Cov(x, y) / Var(s)` (the coefficients of each coordinate regressed on `s`). Equivalent to the whitened projection form. After it
  `Cov(x', y) = 0` (equal class means), the edit removes one dimension of linear signal, an *oblique* projection (it reads along beta and moves
  along d). MLP probes still read the label (MCC 0.97 to 0.98). Explainer page: `adapter_speed/leace_explained.html` (interactive toy).
- **Using it to set a humor level.** `x' = x - (s - t) d`: `s` is measured per sentence, `d` is fixed per layer, `t` is the only chosen number
  (`t = s` is the identity, `t = 0` erases, calibrated `t(p)` sets "p% joke": `t(p) = (logit(p) - b) / a` from a per-(layer, slot) logistic).
- **The Step 9 teacher is NOT whitened LEACE.** `multitask_erase.fit_maps`: direction = normalised class-mean difference per (layer, slot),
  centre = count-weighted mean of the two class means; it reads and moves along the same unit direction (closer to the "shortest path" mode).
  The earlier HTML claim that the teacher is LEACE per template was wrong and is corrected (section 8 of the page).
- **Only `c . d` matters.** `x' = x - ((x - c) . d - t) d = x - (x . d - p) d` with `p = c . d + t`. The part of the centre orthogonal to `d` cancels,
  so the student outputs **one unit vector and three scalars** (positions `p_erase`, `p_1%`, `p_99%` along `d`), not a centre vector. The
  earlier "centre error 0.868" (Finding 33) was measured on the full vector and over-penalises; it is not a measure of the edit error.
- Slots: the teacher has 2,441 slots (task, template, region, offset); per slot and layer there is one fixed direction and centre. The median slot
  has 450 prompts in its smaller class (5 to 95 percentile: 450 to 856; 33 slots below 100). So the student's target takes 2,441 distinct values
  per layer.

## 3. Findings

**S1-F1. The old trainer fed the prompts shortest to longest.** `contextual_student_stages.training_batches` sorted all 27,000 prompts by token
count (`spans[i][0]`) and trained one pass in that order, i.e. tasks and templates in blocks; short detect and compare prompts came early,
long prompts last. This is a likely contributor to the failure in Finding 33 (not proven). The S1 trainer buckets by length but **shuffles the
batch order**. Also, the old trainer capped training tokens at 256 per layer per batch and `contextual_student.py` calls `stages.train(variant, steps, K)`
while `stages.train` takes two arguments (a half-finished K edit, left untouched).

**S1-F2. The S1 split is clean** (`s1_check_split.py`). Train = `fit_prompts.jsonl` (27,000 = 5 tasks x 6 templates x 900). Test = benchmark
items (`ct.eval_rows()`: detect 200 + compare 200, all six templates). 0 of 400 test items share their input, or any field value, with a train prompt.
In train the same input appears under 1.28 templates on average, so any split inside train must be by input, not by prompt.

**S1-F3. First S1 run (256 tokens per layer and batch, 4,500 batches, one epoch, about 1.3 h).** Offline check on the 400 test prompts (edit miss:
0 = teacher's edit, 1 = no edit; cosine = mean cosine of student direction to teacher direction):

| model | params | miss erase | miss 1% | miss 99% | cosine | scalar error (median, layer units) |
|---|---:|---:|---:|---:|---:|---|
| m0 layer only | 74k | 0.962 | 0.942 | 0.944 | 0.228 | 0.036 / 0.090 / 0.090 |
| **m1 direct head** | 2.2M | **0.781** | **0.606** | **0.592** | **0.516** | 0.031 / 0.064 / 0.063 |
| m2 dictionary (K = 64) | 6.2M | 0.824 | 0.686 | 0.675 | 0.431 | 0.030 / 0.071 / 0.061 |

On a 400-prompt train sample (all five tasks, each prompt seen once) m1 has miss 0.821, m2 0.867, m0 0.970. The token state helps (m1 beats m0),
**the dictionary does not help** (m1 beats m2 in every column, the doubt Itai raised). The scalars are easy; the direction is the hard part.
Caveats: train sample and test set differ in tasks; one epoch means the "train" sample is close to unseen data, so train = test does **not**
show underfitting (the word was used loosely and is retracted). m1's training miss kept falling slowly (window means 0.93, 0.87, 0.84, 0.82, 0.80,
0.78 per 750 batches), it was not a clean plateau.

**S1-F4. The 256-token cap discarded 55% of the data, and removing it changed nothing** (`s1_count_tokens.py`: a batch of 6 prompts has about 573
usable slotted tokens per layer, the cap was binding in 100% of batches, keeping 45%; about 1.15M of 2.6M token samples per layer). Retrained on
every token (`--tag full`, 4,500 batches, about 1.7 h): test m1 miss 0.778 / 0.602 / 0.588, cosine 0.520; m2 0.818 / 0.681 / 0.670, cosine 0.435;
m0 0.961 / 0.940 / 0.943, cosine 0.231 (train sample m1 0.814, cosine 0.475). Differences from the capped run are in the third decimal.
So token volume within the 27,000 prompts was not the bottleneck. Still open: number of prompts, number of epochs (all runs are one epoch), capacity,
and whether the token state contains enough information.

**S1-F5. The teacher's direction is mostly signal (noise ceiling).** Two teachers, A (13,452 prompts) and B (13,548), fitted with
`mt.fit_maps` on halves split by input sentence (`s1_noise_ceiling.py`). Split-half cosine of directions per (layer, slot), slot-size weighted:

| layers | split-half cosine | ceiling cosine of the full-data teacher, sqrt(2r / (1 + r)) |
|---|---:|---:|
| 0 to 11 | 0.591 | 0.847 |
| 12 to 23 | 0.709 | 0.901 |
| 24 to 35 | 0.707 | 0.896 |
| all | 0.669 | **0.881** (p10 0.78, median 0.91) |

The ceiling is the cosine a student that knew the true direction would reach with the full-data teacher, under the assumption direction = truth +
independent noise (Spearman-Brown). The best student has 0.52, so there is a real gap that is not explained by teacher noise. The ceiling bounds
noise only; the true directions also differ between slots and the student must infer the slot from the token state.

**S1-F6. The edit-miss metric has a huge noise floor and cannot be the success criterion.** Teacher A against teacher B on the test states:
erase edit miss **1.095** (layers 0 to 11: 1.312, 12 to 23: 0.864, 24 to 35: 1.109), token-weighted cosine 0.685. The edit is `(x . d - p) d`
with `x . d` large and nearly cancelling `p`, so a 47 degree direction difference is amplified by the norm of `x`. A rough estimate (additive
noise, miss linear in noise variance) puts the irreducible miss of a perfect student near 0.3, which is exactly where the agreed 70% gate would
sit. Success must be judged by behaviour.

**S1-F7. Half-data teachers still erase half of the effect** (`s1_half_teacher_behavior.py`, detect n = 200, standard error about 0.05;
gap = P(Humorous | funny) - P(Humorous | plain)):

| condition | P(H funny) | P(H plain) | gap | share of the raw gap removed | detect acc | compare acc |
|---|---:|---:|---:|---:|---:|---:|
| no edit | 0.918 | 0.667 | +0.251 | n/a | 0.655 | 0.570 |
| random-direction control (full teacher) | 0.909 | 0.667 | +0.242 | about 4% | 0.650 | 0.560 |
| teacher A (half data) | 0.909 | 0.767 | +0.142 | about 44% | 0.605 | 0.590 |
| teacher B (half data) | 0.900 | 0.800 | +0.100 | about 60% | 0.585 | 0.580 |
| full teacher | 0.891 | 0.844 | +0.046 | about 82% | 0.560 | 0.540 |

All replies valid JSON. A and B do not differ beyond the standard error; raw versus A is about two standard errors. More teacher data erases more,
so estimation noise matters behaviourally, but the edit miss does not predict behaviour (S1-F6). Hypothesis (untested): a student pools across
slots through the token state and might average out some teacher noise.

**S1-F8. State of the evidence.** (1) The token state helps and the dictionary adds nothing. (2) The direction target is learnable in principle
(0.88 ceiling vs 0.52). (3) More tokens per prompt does not help. (4) The metric used so far is not trustworthy. (5) Student **behaviour** under
the S1 students has not been measured; the half-teacher table gives the reference points (raw +0.25, control +0.24, half teachers +0.10 to +0.14,
full teacher +0.05).

## 4. What was built (committed 2026-12-07; the readout student of sections 12 to 14 is described there)

| file | purpose |
|---|---|
| `s1_check_split.py` | train/test overlap check |
| `s1_count_tokens.py` | usable slotted tokens per batch vs the cap (tokenizer + slotter, no LLM) |
| `s1_student.py` | `LayerOnly` (m0), `DirectHead` (m1), `Dictionary` (m2), `LegacyView` (adapter so the old `StudentWall` runs them), loss |
| `s1_stages.py` | `--stage smoke / train / offline / behave`, `--tag NAME`, `--max-tokens N` (default every token); `Capture` runs a batch through the frozen model and returns the states of slotted usable tokens |
| `s1_noise_ceiling.py` | `--stage fit / analyze / edit_miss` |
| `s1_half_teacher_behavior.py` | `--stage run / summary` |
| `run_s1.sh`, `run_s1_chain.sh` | thin launchers |
| `contextual_student_stages.py` | `run(variant)` split into `run` + `evaluate_student(student, tag, ...)` (behaviour identical); the half-finished K edit is untouched |
| `leace_explained.html` | explainer page |

Model details. Inputs: RMS-normalised token state (2,048) + a 32-dimensional layer embedding. Outputs: unit direction `d` and three positions
`p = m_l + sigma_l * p_tilde` (per-layer mean and spread of the teacher's positions). m0: learned `d` and `p_tilde` per layer. m1: Linear(2080, 512),
GELU, two linear heads (2048 and 3) added to a learned per-layer base (initialised from the teacher's layer means, heads zero-initialised, so m1
starts exactly at m0; a small deviation from the design Itai approved, which had no per-layer base). m2: K = 64 atoms per layer (direction and
three scalars, k-means initialised from the teacher), query MLP 2080 -> 512 -> 128, softmax attention. Loss per (layer, batch): the squared distance
between the student's and the teacher's edit divided by the teacher's edit energy, for erase, 1% and 99% (weights 1, 0.5, 0.5) + 0.2 (1 - cosine)
+ 0.1 Huber on the scalars in layer units. AdamW, lr 1e-3 (m0) and 2e-4 (m1, m2), gradient clipping 1.0, batch 6 prompts, one epoch, shuffled batch order.
The edit through `LegacyView` equals the direct edit (smoke test).

## 5. Reproduction and artifacts

```
venv/bin/python -W ignore adapter_speed/s1_check_split.py
sh adapter_speed/run_s1.sh --stage train --tag full                 # all tokens, resumable, artifacts/s1_students_full.pt
sh adapter_speed/run_s1.sh --stage offline --split test --tag full  # also --split train
venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage behave --models m1 --tag full   # run 2026-12-07, about one hour (section 16)
python3 adapter_speed/s1_behave_summary.py                                               # gap / says-Humorous / invalid table
venv/bin/python -W ignore -u adapter_speed/s1_noise_ceiling.py --stage fit|analyze|edit_miss
venv/bin/python -W ignore -u adapter_speed/s1_half_teacher_behavior.py --stage run|summary
```
Results: `results/s1_offline_{test,train}[_full].json`, `results/s1_noise_ceiling.json`, `results/contextual_runs/s1half_*.json`; logs `results/s1_train.log`,
`s1_noise_fit.log`, `s1_chain.log`. Checkpoints (large, untracked, do not `git add`): `artifacts/s1_students.pt` (256-token run), `s1_students_full.pt`,
`s1_noise_half_A.pt` and `_B.pt` (1.4 GB each).

## 6. Not done

- Behaviour of m0 and m2 under S1 (only m1 was run, section 16). Split S2 to S4. Phase B (on-policy: at inference each layer sees states
  already edited by lower layers; every S1 student was trained on raw states only).
- Capacity and optimisation tests, more than one epoch, number-of-prompts curve, whether the state identifies the slot (all proposed below).
- K = 256 for the dictionary (no longer a priority: m2 does not beat m1).

## 7. Proposed next experiment (design only, not run): cached-state fast loop

*Status 2026-12-07: still not built. After sections 14 and 16 it is the proposed next step, together with the offline diagnosis of the 1% failure (section 17, item 13).*

Why: the frozen model does not depend on the student in S1, so its states can be computed once and reused for any number of epochs and
student variants. A full pass costs about 1.5 h, which makes every question slow. The full cache (all 36 layers, all tokens) would be about
760 GB in fp32 (380 GB in fp16); the disk has 1.5 TB free, RAM is 52 GB.

Proposal: one pass (about 1.5 to 2 h) caching, in fp32, **4 layers (5, 15, 25, 35) for all 27,000 train prompts and the 400 test prompts**
(all slotted usable tokens: about 2.6M tokens per layer, about 85 GB for train), plus per token: prompt id, slot id, position, item span, humor label.
A random 5% of train inputs (split by input) is kept as a validation set. Then, in minutes per run:

- A. **Data and epochs**: m1 on N = 1k, 3k, 9k, 25k prompts, 1, 5, 20 epochs; train vs validation vs test cosine and miss. Reading: validation rising
  with N means data-limited; train near 1 and validation low means generalisation gap; both low means capacity, optimisation or information.
- B. **Capacity and optimisation**: hidden width 512 / 2048, depth 1 / 3, learning rate, separate heads per layer; overfit a 200-prompt subset to
  see whether m1 can reach cosine near 1.
- C. **Information in the token state**: (i) decode the slot id from the state alone (accuracy); (ii) add oracle context inputs (task, template,
  offset from item start and from prompt end) to get the upper bound of context; (iii) state + position. If the state does not identify the
  slot, the direction cannot be recovered from it, which would be a design change (not a tuning problem).
- D. **Teacher-noise check in the student pipeline**: train on teacher A's targets, score against teacher B's.
- E. **A better offline proxy than edit miss**, validated first: fraction of the class separation along the teacher axis removed by an edit, on the 200 detect
  test prompts, computed for the full teacher, half teachers A and B and the random control, whose behaviour is known (82%, 44%, 60%, 4%). It is
  used only if it ranks them correctly.

Limits: four layers only; raw (unedited) states, so no on-policy shift; no generation, so behaviour still needs the real runs (Step 1 below).
Decision rules: rising validation curve -> more data and epochs through the cache (and a 36-layer cache); capacity matters -> larger head, then
re-run the full pass; the state does not identify the slot -> change the inputs or the formulation; everything saturates near 0.5 -> the limit is
information or teacher noise, consider a denoised target.

Step 1 (agreed as necessary, postponed by Itai): behavioural erase and random control for m0, m1, m2 (about 45 to 60 minutes; needs an option so
`evaluate_student` can skip the switching conditions), judged against raw +0.25, control +0.24, half teachers +0.10 to +0.14, full teacher +0.05.

## 8. Structure of the three scalars (teacher-only analysis, 2026-12-06; `s1_scalar_structure.py`, `s1_position_scale.py`)

Per (layer, slot) the teacher calibrates `logit P(funny) = a z + b` with `z = (x - c) . d`. The three positions are a re-encoding of three numbers:
`p_erase = c . d` (call it `p0`), `p_1% = p0 + (-4.595 - b) / a`, `p_99% = p0 + (4.595 - b) / a`.

- **`z = 0` is the mean, not the median**: `c` is the count-weighted mean of the two class means of the slot. It coincides with the 50% point here: the
  smaller class has 0.467 / 0.5 / 0.5 of the slot (5 / 50 / 95 percentile), so the classes are balanced, and P at `z = 0` is 0.486 / 0.497 / **0.501** /
  0.507 / 0.521 (5 / 25 / 50 / 75 / 95 percentile over 87,838 (layer, slot) pairs).
- **The offset `b` is about 0**: |b| percentiles 5 / 25 / 50 / 75 / 95 = 0.002 / 0.009 / **0.020** / 0.040 / 0.096 logits (the 1% / 99% points are at 4.595).
  So 1% and 99% sit symmetrically: `p_1% = p0 - h`, `p_99% = p0 + h`, `h = 4.595 / a`. **There are two free scalars, not three** (`p0` and `a`); the
  third is redundant.
- **The slope `a` cannot be made constant**: median 4.14, 5 to 95 percentile 0.32 to 18.5; std of log a across slots within a layer about 1.0 (a factor
  2.7), median a falls from 11.9 (layer 0) to 0.59 (layer 35). It can be folded into the length of the direction: `w = a d`, `l(x) = w . x + beta0 = logit P`,
  `beta0 = -a p0`; the targets become the constants -4.595 (1%), 0 (erase), +4.595 (99%), and the edit `x' = x - (l - l*) w / |w|^2` is the same edit
  (algebraically exact). This is "predict the logistic readout itself (weights and bias)": 1 vector + 1 scalar, the norm of `w` carrying the slope.
- **The position `p0` (bias) cannot be removed**: the std of `p0` across slots is as large as the half-width `h` in every layer (layer 0: 0.43 vs 0.39;
  layer 14: 0.57 vs 0.98; layer 28: 1.98 vs 1.95; layer 35: 8.44 vs 7.86). A per-layer-constant `p0` is off by 0.05 / 0.15 / **0.41** / 0.97 / 1.77 `h`
  (10 / 25 / 50 / 75 / 90 percentile, slot-weighted); 76% of slots within 1 `h`, 37% within 0.25 `h`. An erase error of one `h` leaves the state at the 1% or 99%
  point (logit +-4.6); 0.25 `h` leaves it at logit +-1.15 (24% / 76%). The natural unit for scalar errors is therefore `h`.
- **Caveat on S1-F3**: "the scalars are easy" was measured in layer-spread units (median 0.03 to 0.09), which are not `h` units and are token-weighted, whereas the
  constant-guess figures above are slot-weighted (token-weighted errors are much smaller because most tokens sit in slots near the layer's typical centre).
  The student position error in units of `h` has not been measured; it should be added to the offline check.
- A Gaussian two-class reading gives `a = Delta / sigma^2` (`Delta` = class-mean distance along `d`, `sigma` = within-class std along `d`), hence
  `h = 4.595 sigma^2 / Delta`: still two numbers (`p0` and `a`), so predicting a mean and a spread is a re-parametrisation, not a reduction. `Delta` and
  `sigma` are not stored; they can be accumulated in a caching pass if a "predict mean and std" target is to be tried.

## 9. Structure of the teacher's direction (teacher-only analysis, 2026-12-07; `s1_direction_structure.py`, `s1_pairwise_similarity.py`)

Slot layout (`multitask_erase.Layout`): 2,440 slots = 203 **item** slots (one block per task, offsets counted from the item end, shared by all templates of the task:
detect 35, transform 35, explain 37, locate 34, compare 62) + 2,237 **post** slots (one block per (task, template), offsets after the item end, 60 to 122 per block).
So 92% of the slots are template-wording tokens at a fixed offset after the sentence. Tokens before the item are not edited.

- **Q1, the directions are high-dimensional.** Replacing every slot direction by its rank-k approximation (oracle coefficients, slot-size weighted) leaves a mean cosine of
  k = 1: 0.29 / 0.21 / 0.19; k = 4: 0.45 / 0.42 / 0.37; k = 16: 0.60 / 0.57 / 0.50; k = 64: 0.76 / 0.73 / 0.67; k = 128: 0.84 / 0.81 / 0.76 (layers 0 to 11 / 12 to 23 / 24 to 35).
  A low-rank code of a few coefficients cannot represent the direction (m1's test cosine 0.52 happens to equal the rank-16 oracle; this is an observation, not an explanation).
- **Q2, what determines a post slot's direction** (mean pairwise cosine between two post-slot directions; layers 0 to 11 / 12 to 23 / 24 to 35):

| pair | cosine |
|---|---|
| same task, same offset after the item end, different template | 0.66 / 0.54 / 0.44 |
| same task and template, adjacent offsets | 0.32 / 0.32 / 0.24 |
| same task and template, offsets 10 or more apart | 0.18 / 0.11 / 0.08 |
| different task, same offset | 0.20 / 0.12 / 0.08 |
| one slot, teacher A vs teacher B (half data each) | 0.62 / 0.72 / 0.75 |

  If the template did not matter and only estimation noise differed, two full-data estimates of the same direction would agree at 2r / (1 + r) with r the split-half value:
  0.77 / 0.84 / 0.86. The observed 0.66 / 0.54 / 0.44 means the direction is mostly set by **(task, offset after the item end)**, with a template-specific part that grows with depth
  (about 86%, 64%, 51% of the explainable similarity is shared across templates). The direction changes quickly with the offset (adjacent 0.3, far 0.1) and is almost unrelated
  across tasks (same level as far offsets), which matches Finding 31 (a bank shared across tasks is weak). Item slots: cosine to the mean of the same task's item slots 0.57 to 0.67.
- Implication (hypothesis, not yet tested): the direction behaves like a **lookup keyed by (task, offset)** plus a depth-growing template correction, not like a smooth function of the
  state. The natural student is then a *context identifier* with per-context stored readouts, instead of a regressor of 2,048 numbers. Cheap tests: (a) behavioural erase with a bank
  pooled over templates per (task, offset), built from the saved maps (erase needs only the pooled direction and the mean of the centres), (b) how well the task and the offset can be
  decoded from the token state (the hook already knows the offset from the item span).

## 10. Parametrisations of the edit, the minimum to predict, and Itai's no-memorisation constraint (2026-12-07)

**Constraint (Itai):** nothing in the model may integrate fixed or frozen data per phrasing of the train set (no per-slot, per-template, per-(task, offset) tables or
prototypes); the model must generalise, not memorise. **This retracts the "context identifier with stored per-context readouts" proposal of section 9**, and it also
disqualifies the dictionary student m2 in spirit (its atoms are initialised from, and then stay close to, per-slot teacher directions). Per-layer constants are not per-phrasing and
are allowed (m0, the per-layer base of m1). Caveat: a network can also memorise implicitly through its weights; only held-out phrasings (S2) or tasks (S3, S4) can show that.

Equivalent forms of one edit (`x` = token state, `y` = joke label, `p` = the level the user chooses, P(funny) after the edit):

| form | equation | predicted | chosen / computed |
|---|---|---|---|
| 1 original | `x' = x - (s - t) d`, `s = (x - mu) . d`, `t = (logit p - b) / a` | `d`, `mu` (2 vectors), calibration `a`, `b` | `s` computed from `x`; `p` chosen |
| 2 | only `mu . d` matters: `x' = x - (x . d - P) d` | `d`, `p0 = mu . d`, `a`, `b` (the three positions are `p0`, `p0 -+ h`-type combinations) | |
| 3 | `b ~ 0` (balanced classes, P at the centre = 0.501) | `d`, `p0`, `a` | erase = `p = 0.5` |
| 4 logit form | `l(x) = w . x + beta0 = logit P(funny)`, `w = a d`, `beta0 = -a p0`; `x' = x - (l(x) - logit p) w / |w|^2` | **`w` (2,048, length = slope) and `beta0` (1)** | `l(x)` computed; `logit p` chosen (erase: 0, 1%: -4.595, 99%: +4.595) |
| 4' | same with the current logit `l_hat` in place of `beta0` (`beta0 = l_hat - w . x`) | `w`, `l_hat` | same count, better scaled (O(1), directly in logit units) but harder to compute |

Minimum for this edit family: **2,048 + 1 numbers** (`w`, `beta0`). Not predicted: `s` / `l(x)` (computed from `x`), the target levels (chosen), the offset `b` (about 0).
Fixed phrasing (teacher): `d = (m1 - m0) / |m1 - m0|` (`m_k` = class mean of `x` at the slot), `mu` = count-weighted mean, `(a, b)` from a logistic fit of `y` on `z = (x - mu) . d`,
`w = a d`, `beta0 = b - a mu . d`: this regenerates the training targets (`w`, `beta0`) for any labelled phrasing.

What the structure of section 9 implies for the constraint: the direction is nearly unrelated across tasks at the same offset (post slots: cosine 0.20 / 0.12 / 0.08) and only 0.66 / 0.54 / 0.44
across templates of one task, so a predictor of `w` from the state alone should not be expected to transfer to a new task (S3, S4) and at best to a new template of a seen task (S2) up to
those cosines. This is an inference from the teacher's own numbers, not a test. A readout *computed* from the frozen model instead of predicted (for example the gradient of the model's
humor-answer logit with respect to the token state) would need no per-phrasing data at all; untested, and it would first have to be compared with the class-mean direction.

Explainer page for sections 8 to 10 (original equation, each reparametrisation step, what `w` and `beta0` mean, interactive toy whose numbers are computed on the page and
checked against the original form): `adapter_speed/edit_parameterization.html`. Final convention used there and from now on: `l(x) = w . x + beta0`, `l* in [-1, +1]`
with -1 / 0 / +1 = the 1% / 50% / 99% points (`kappa = ln 99 = 4.595` is a convention; erase does not depend on it; the class-mean convention is an untested alternative).

## 11. Scale of the targets (w, beta0) (teacher-only, 2026-12-07; `s1_target_scales.py`)

Percentiles 10 / 50 / 90 / 99 pooled over the layers of a band (`|beta0|`, `|w| = 1/h`):

| layers | `|beta0|` | `|w| = 1/h` |
|---|---|---|
| 0 to 11 | 0.05 / 0.43 / 1.85 / 4.4 | 0.38 / 1.8 / 4.5 / 8.7 |
| 12 to 23 | 0.05 / 0.35 / 1.46 / 3.3 | 0.20 / 1.0 / 2.6 / 4.4 |
| 24 to 35 | 0.05 / 0.50 / 2.2 / 4.6 | 0.07 / 0.39 / 1.35 / 2.8 |

`beta0` is O(1), not a large number cancelling `w . x`: the humor axis is nearly orthogonal to the bulk of the state (`|mu_slot|` 3 to 38, `p0 = mu . d` small), so `w . x`, `beta0` and
`l` are all O(1). The worry that led to a "unit direction + log h + p0" output was unfounded; **outputs are `w` and `beta0` directly** (Itai's decision), with at most fixed per-layer scale
constants. Centring on the layer-wide mean state barely changes `beta0` (median 0.37 vs 0.43), so it is not needed. Itai also dropped m0: only the plain MLP (m1-style) is retrained,
without the dictionary (no-memorisation constraint). The remaining difficulty of `beta0` is not numerical: it is `-w . mu_slot`, a property of the token type's population mean, which a single
state cannot reveal (the ambiguity is O(1) in `l` units).

**Accepted design for the retraining (Itai, 2026-12-07).** One plain MLP (no m0, no dictionary): input = RMS-normalised state + layer embedding; trunk 512; `w` head (2,048, times a fixed per-layer
constant `1 / median h`); `beta0` head = small MLP on `[trunk features, w]` (one scalar). The scalar `q = w . x` is not fed to it. The earlier idea of an internal centre vector `mu_hat` plus an
offset `c` was withdrawn: it brings back a 2,048-vector, against the point of the reparametrisation. Loss: edit loss at `l* = 0, -1, +1` (weights 1, .5, .5), reading loss (Huber on
`l_S(x) - l_T(x)`, .5), `0.2 (1 - cos(w_S, w_T))`, `0.1` Huber on `log(|w_S| / |w_T|)`. Page: `edit_parameterization.html` section 6.

## 12. Implementation of the readout student (written 2026-12-07, NOT yet run on real data)

Files (old `s1_student.py`, `s1_stages.py` and their results / checkpoints are untouched; the old `m1` stays the "before" row):

| file | content |
|---|---|
| `s1_readout.py` | targets `w_T = d / h`, `beta0_T = -(mu . d) / h` (`h = (t99 - t01) / 2`), the model, the loss, `LegacyView` (runs the model in the existing `StudentWall` hook) |
| `s1_readout_metrics.py` | offline metrics and reference rows |
| `s1_readout_stages.py` | `smoke`, `train`, `offline`, `behave` |
| `s1_readout_test.py` | 9 unit tests on synthetic data (all pass; no model, no teacher files) |

Model: input = RMS-normalised state + layer embedding (32); trunk `Linear(2080, 512) + GELU`; `w = scale_l * Linear(512, 2048)(h)`; `beta0 = MLP([h, w_raw])` (hidden 128, one scalar).
Parameters: trunk 1,065,472, `w` head 1,050,624, `beta0` head 327,937, layer embedding 1,152. The only stored constant is `scale_l = 1 / median h` of layer `l` (a buffer).
`forward` returns exactly `(w [N, 2048], beta0 [N])`; a test asserts that, and that no other head, buffer or per-layer base vector exists. Widths are CLI flags (`--hidden`, `--beta-hidden`).
Decisions: no clipping of `h` (robust losses instead); the `beta0` head receives the unscaled `w`; `w` head initialised with std 0.002 so `|w_raw|` starts near 1; AdamW lr 3e-4 with a
100-step linear warm-up (from scratch, no zero-initialised warm start), one pass over the 27,000 training prompts (4,500 batches), every token.
Loss: edit loss at `l* = 0, -1, +1` (weights 1, .5, .5, computed without building [N, 2048] edits), reading loss 0.5 (Huber on `l_S - l_T`), `0.2 (1 - cos)`, `0.1` Huber on `log |w|`.

Offline table (`--stage offline`, 400 test prompts and a 400-prompt train sample), all judged by the TEACHER's readout `l_T`, no labels:
cosine to the teacher; `|l_T(x')| / |l_T(x)|` after the erase edit (median and mean: 0 = nothing left for the teacher's readout, 1 = untouched); for the student also reading error,
reading correlation, `|beta0|` error, `|log |w||` error and the edit miss at the three levels. Reference rows computed on the same tokens: half-data teachers A and B (behaviour known: about
44% and 60% of the gap closed) and a random direction with the student's centre (behaviour control, about 4%). The residual metric is only to be trusted if it ranks these rows correctly.
Commands: see the docstring of `s1_readout_stages.py` (smoke, train, offline, behave).

## 13. Is the small MLP enough? (2026-12-07; `s1_head_capacity.py`, `results/s1_train.log`)

- **Rank ceiling of the w head.** The head is one linear map shared by all 36 layers (the layer enters only through the trunk), so its outputs lie in one k-dimensional subspace.
  Oracle bound (best rank-k reconstruction of all unit directions of all layers pooled, slot-count weighted, mean cosine): k = 64: 0.535, 128: 0.613, 256: 0.703, **512: 0.801**,
  **1024: 0.905**, 2048: 1.000. The noise ceiling of the teacher direction is about 0.88, so a 512-wide head cannot reach it even with perfect coefficients; 1024 can.
- **Not yet the binding constraint.** Old m1 (512 wide, one hidden layer): test cosine 0.52, train sample 0.49 (no overfitting, but each prompt was seen once). Training loss was still
  falling at the end of the single pass: 1.58 (batch 2,500), 1.48 (3,000 and 3,500), 1.44 (4,000), 1.33 (4,500); cos gap 0.45 to 0.41. So at 0.52 the limits are training length and the trunk,
  not the head rank; the rank ceiling starts to bind only if training gets near 0.7 to 0.8.
- **Trunk.** One hidden layer has to identify which of about 88k (layer, slot) contexts a state belongs to; depth is the cheaper way to get that than width.
- Cost of a bigger net is small: the frozen 3B model forward dominates the time per batch.

**Update after section 13 (Itai approved): the trunk is two hidden layers of 1,024 units** (`--hidden 1024 --depth 2`, defaults), the `w` head reads the 1,024 features, and its init std is
`0.045 / sqrt(hidden)`. Parameters: trunk 3,180,544, `w` head 2,099,200, `beta0` head 393,473, layer embedding 1,152 (5.67M in total; the numbers of section 12 were for the 512 / one-layer version).
Smoke stage on real data passed (shapes, finite loss at layers 0 / 17 / 35, hook == logit form). Training started 2026-12-07 12:47 (local): `results/s1_readout_train.log`, checkpoint
`artifacts/s1_readout.pt` (every 50 batches, resumable), about 1 batch per second (about 75 minutes for the 4,500 batches). Not yet evaluated.

## 14. Result: readout student (w, beta0), 2 x 1024 trunk, one pass (2026-12-07; `results/s1_readout_offline_{test,train}.json`)

Training: 4,500 batches in 90 minutes. Start (batches 10 to 50) to end (last 10 logs): cosine gap 0.900 to 0.489, reading loss 0.035 to 0.017, erase miss 1.019 to 0.792, total loss 2.445 to 1.634.
Offline, judged by the teacher's readout `l_T` (typical `|l_T|` of a token before any edit: median 0.123 test / 0.109 train, i.e. tokens sit close to neutral):

| row | cosine to teacher, test / train | erase residual, median ratio, test / train |
|---|---|---|
| **student** | **0.527** / 0.479 | **0.852** / 0.852 |
| half-data teacher A | 0.913 / 0.908 | 0.325 / 0.356 |
| half-data teacher B | 0.918 / 0.912 | 0.334 / 0.337 |
| random direction (student's centre) | 0.000 / 0.000 | 1.000 / 1.000 |

The residual ranks the references as the behaviour does (control worst, half teachers best), so it is usable as a coarse proxy (it does not separate A from B, whose behaviour differs: 44% vs 60%).
The student removes about 15% of the teacher's humor reading, the half teachers about 67%. Train equals test (no overfitting; one pass).
Student, test: edit miss at erase / 1% / 99% 0.816 / 0.651 / 0.636 (old m1: 0.778 / 0.602 / 0.588; old m1 cosine 0.520). Reading error median 0.112 (about the size of the signal itself, 0.123), reading
correlation 0.557, `|beta0|` error median 0.252 (twice the typical `|l_T|`), `|log |w||` error median 0.349 (about 40% in the norm of `w`).
The 1% / 99% edit-miss ratios differ between the test and the train sample (0.65 vs 0.94): they are energy-weighted and dominated by few large-step slots; use cosine and the residual instead.

**Conclusion: no improvement over the old m1** (cosine 0.527 vs 0.520, edit miss slightly worse) despite the new form, the reading loss and a trunk twice as wide and deep. Since the `|beta0|` error (0.25)
is about twice the signal (0.12), the teacher's direction combined with this student's `beta0` would leave about twice the original reading (worse than no edit): the neutral position is the most
demanding output (it must be accurate to a small fraction of the step `h`) and a single state does not reveal it. Not tested: whether more epochs help (the loss was still falling), and behaviour
(`--stage behave`, not run).

## 15. Decision, and an idea that was rejected (2026-12-07)

**Decision (Itai):** the (w, beta0) retraining did not beat the old design, so we go back to the old one: a unit direction `d` and three scalars (`p_erase`, `p_1%`, `p_99%`) = old m1. The readout files
(`s1_readout*.py`, `s1_train_status.py`, `s1_head_capacity.py`, section 14) stay in the repo as the record of a negative result. Behaviour test started on the old m1 trained on every token:
`s1_stages.py --stage behave --models m1 --tag full` (log `results/s1_behave_m1_full.log`, results `results/contextual_runs/student_s1_full_m1_*.json`).

**Idea, not tested: estimate the neutral position from unlabeled statistics instead of predicting it.**
`p_erase = mu . d` where `mu` is the teacher's centre = the count-weighted mean of the two class means = the plain average of the states at that slot over the prompts (balanced classes): it needs no label.
A single state cannot reveal it (`x . d - p0 = l h` mixes it with the humor reading `l`), and the student's `beta0` error was 0.25, twice the typical `|l_T|` (0.12).
At inference, group the unlabeled states of the batch by slot (same template wording after the item, same offset from the item end; the key comes from the prompt's own token ids, no stored table) and set
`p_erase = mu_hat . d_hat` with `mu_hat` the batch mean at that slot and `d_hat` the student's direction. Estimated precision: the std of `l_T` over tokens is about 0.2 (from median 0.123 / mean 0.163 of `|l_T|`, assuming a bell shape),
so the error of a mean over n prompts is about `0.2 / sqrt(n)`: 0.08 for n = 6, 0.04 for n = 30, against 0.25 now.
Caveats: (1) the unlabeled mean is prevalence-weighted: a batch that is 80% jokes shifts `mu_hat` by `0.3 Delta` along `d`; (2) n = 1 gives no edit (`mu_hat = x`); a shrinkage estimator (student prediction as prior, batch mean as
evidence) falls back to the prediction for small n; (3) the edit of a prompt depends on the other prompts of the batch (test-time adaptation); (4) the direction stays the bottleneck: with a perfect position the erase residual would be
about `1 - cos^2` = 0.72 for cos 0.53 (rule of thumb) against 0.85 now, i.e. about 28% of the teacher's reading removed instead of 15%, while the half teachers (cos 0.91) remove about 67%.
Cheap offline test (about 5 minutes, no generation): slot means from subsets of n = 6 / 30 / all test prompts, erase residual with the student's direction and `mu_hat . d_hat`, against 0.85; and with the teacher's direction as a check.

**REJECTED by Itai (2026-12-07):** the batch-statistics idea above is out. Any method must work on a single prompt, with no dependence on other prompts or on a batch. (It would also have needed a
batch of one to behave sensibly, which it does not.) Do not propose batch-level or test-time statistics again.

## 16. Behaviour of the old m1 (unit direction + 3 scalars, trained on every token), S1 (2026-12-07; `results/contextual_runs/student_s1_full_m1_*.json`, `s1_behave_summary.py`)

Detect task, 200 items (6 templates, sentence-disjoint from training). gap = P(says Humorous | joke) - P(says Humorous | not a joke); says_H over valid answers; invalid = share of unparseable replies.
Each gap has about +-0.1 (95%) of sampling uncertainty at this size.

| condition | teacher gap / says_H / invalid | old m1 gap / says_H / invalid |
|---|---|---|
| raw model | 0.25 / 0.81 / 0.00 | same |
| erase | 0.05 / 0.87 / 0.00 | **0.15** / 0.86 / 0.00 |
| erase control (random direction) | 0.24 / 0.80 / 0.00 | 0.28 / 0.80 / 0.00 |
| set 1% | 0.03 / **0.37** / 0.05 | **none valid** / 1.00 invalid |
| set 1% control | 0.01 / 0.92 / 0.14 | 0.02 / 0.91 / 0.15 |
| set 99% | 0.00 / 1.00 / 0.06 | 0.02 / 0.97 / 0.16 |
| set 99% control | 0.06 / 0.84 / 0.17 | 0.07 / 0.76 / 0.21 |

Earlier `state` student (dictionary): erase gap 0.13, control 0.25, 1% all invalid, 99% 0.97: the same picture.
Accuracy, paired over the same items (drop versus the raw model, 95% interval): detect: teacher +0.095 +- 0.051, old m1 +0.045 +- 0.051, m1 control -0.015 +- 0.022; compare: teacher +0.030 +- 0.062,
old m1 +0.120 +- 0.061 (accuracy 0.45, below chance; possible side effect, only suggestive at n = 200).

Reading: the erase closes about 40% of the raw gap (the teacher about 80%, the random control nothing); the 99% switch works about as well as the teacher's (but the raw model already says Humorous 81% of the time, little headroom);
the 1% switch fails completely: every one of the 400 replies is broken text with invalid JSON. The student's 1% control (random direction with the same offsets) is only 15% invalid, like the teacher's, so the breakage is specific to the
student's own direction combined with its own 1% offset, not to the offset size alone. Cause not yet diagnosed.
This is the easiest setting (random split, seen phrasings); S2 to S4 can only be worse.

## 17. Chronological log of 2026-12-07: what was tried, discussed, retracted and decided

1. **Question (Itai):** what is the smallest set of parameters the student has to predict, chosen so that the model has a good chance of predicting them. First step: the slot layout
   (`multitask_erase.Layout`): 2,440 slots per layer = 203 item slots (offsets counted from the item end, shared by all templates of a task: detect 35, transform 35, explain 37, locate 34,
   compare 62) + 2,237 post slots (30 (task, template) blocks of 60 to 122 offsets after the item). Tokens before the item are not edited. So 92% of the slots are template-wording tokens at a fixed offset.
2. **Structure of the direction (section 9):** high-dimensional (rank-16 oracle cosine 0.50 to 0.60, rank-64 0.67 to 0.76 per layer band; pooled over layers for a shared head: 64 -> 0.535, 128 -> 0.613,
   256 -> 0.703, 512 -> 0.801, 1024 -> 0.905); set mostly by (task, offset after the item), with a template part that grows with depth; nearly unrelated across tasks at the same offset (0.20 / 0.12 / 0.08).
   The first "cosine to the group mean" numbers were inflated by groups of one (item slots) and by group size 6; replaced by pairwise cosines.
3. **Structure of the scalars (section 8):** `b` is about 0, so the 1% and 99% positions are symmetric around the erase position and there are two free scalars, not three; the slope cannot be made constant
   (std of log a about 1.0 within a layer); the position `p0` cannot be dropped (its spread is as large as `h`). The old finding "the scalars are easy" (S1-F3) was measured in layer-spread units and is withdrawn.
4. **The equation and its re-parametrisations (section 10, explainer page `edit_parameterization.html`):** original `x' = x - (s - t) d` with `d` and `mu` (2 vectors) and calibration; only `mu . d` matters;
   `b = 0`; fold the slope into the vector (`u = a d`); rescale by `kappa = ln 99 = 4.595` so that -1 / 0 / +1 are the 1% / 50% / 99% points: `w = u / kappa`, `beta0 = -w . mu`,
   `x' = x - (l - l*) w / |w|^2`. Minimum: 2,048 + 1 numbers. `kappa` is a convention (the name "extreme = 1% / 99%"), not something the data produces; erase does not depend on it. An alternative that needs no
   `kappa` and no logistic fit (let +-1 be the two class means, `w = 2 (m1 - m0) / |m1 - m0|^2`) is not equivalent (different amplitude of the 1% / 99% edits) and was not tested.
   The explainer page computes everything on the page and checks that the original and final edits agree (2e-15).
5. **Retraction 1 (Itai's no-memorisation constraint, ground rule 6):** my proposal of a "context identifier with stored per-context readouts" is withdrawn, and the dictionary student is disqualified in spirit.
6. **Retraction 2 (output design):** I first proposed a network that outputs a unit direction, `log h` and `p0` (to avoid a conditioning problem I had not measured). Itai: the agreed output is one vector and one scalar.
   The measurement (section 11) showed `beta0` and `|w|` are O(1), so no such split was needed. **Retraction 3:** I then proposed a `beta0` head built from an internal centre vector `mu_hat` and an offset `c`
   (bringing back a 2,048-vector); withdrawn. Final design: plain MLP, `w` head, and a small `beta0` head that receives the trunk features and the predicted `w`; the scalar `q = w . x` is deliberately not fed
   (it contains the sentence's own humor signal); no `m0`, no dictionary, no per-layer base vectors.
7. **Capacity (section 13):** the old m1 was still improving when its single pass ended; a 512-wide shared head has a hard ceiling of 0.80 below the teacher's noise ceiling 0.88; trunk and head were widened to
   two hidden layers of 1,024 (5.67M parameters).
8. **Implementation and checks (section 12):** `s1_readout.py`, `s1_readout_metrics.py`, `s1_readout_stages.py`, `s1_readout_test.py` (9 synthetic unit tests, all pass), smoke stage on real data. Two bugs were found by running:
   a float64 conversion that the Mac GPU backend does not support (metrics), and per-band pooling over empty bands (metrics test). Trained 4,500 batches in 90 minutes.
9. **Result (section 14):** no improvement over the old m1 (cosine 0.527 vs 0.520, erase miss 0.816 vs 0.778). A new offline proxy, the erase residual `|l_T(x')| / |l_T(x)|` judged by the teacher's readout, ranks the
   reference rows as the behaviour does (random control 1.00, half teachers 0.33, student 0.85). The student's `beta0` error (0.25) is twice the typical `|l_T|` (0.12).
10. **Decision (Itai):** go back to the old design (unit direction + three scalars = old m1). The readout files stay as the record of a negative result.
11. **Idea and rejection (section 15):** estimate the neutral position from unlabeled statistics of the current batch. Rejected by Itai: it has to work on a single prompt.
12. **Behaviour test on the old m1 (section 16):** erase gap 0.25 -> 0.15 (teacher 0.05, random control 0.28); 99% about as good as the teacher; 1% breaks the model (all replies invalid), specific to the student's own
    direction and offset (its random-direction control is only 15% invalid). Detect accuracy drop versus raw: teacher +0.095 +- 0.051, m1 +0.045 +- 0.051, control -0.015 +- 0.022; compare accuracy under m1's erase 0.45.
13. **Proposed, not done:** (a) offline diagnosis of the 1% failure (student vs teacher 1% offsets per layer and token; my guess is a scale error, unverified); (b) the cached-state loop of section 7 to separate
    "undertrained" from "not learnable from a single state"; (c) behaviour of m0 and m2; (d) S2 to S4 and on-policy phase B; (e) storing `Delta` and the within-class std per slot; (f) longer training (the loss was
    still falling); (g) pushing the repository and backing up the large artifacts (section 18).

Caveats to keep in mind: every behaviour number is S1 (seen phrasings, easiest split), n = 200 per task, a single gap has about +-0.1 of sampling uncertainty; the 1% / 99% offline edit-miss ratios are dominated by a few
large-step slots and differ between the test and train samples (0.65 vs 0.94); the compare-task drop is only suggestive.

## 18. Where things live, what is only on this machine, push status (2026-12-07)

- **Git (pushed 2026-12-07):** branch `main`, remote `origin` = `git@github.com:ItaiSchwed/concept-correlation.git` (public). 66 commits were ahead of `origin/main` (`b6bf2ec`); they were pushed as a
  fast-forward to `659debe`. SSH (port 22) to github.com is blocked on this network, so the push used HTTPS with the GitHub CLI's stored login (done once with `gh auth login --hostname github.com --web`,
  token in the macOS keychain): `git -c url."https://github.com/".insteadOf="git@github.com:" -c credential.helper= -c credential.helper='!gh auth git-credential' push origin main`.
  Because the repository had just been made public, the 66 unpushed commits were first rewritten locally (`git filter-branch --tree-filter`) to replace the employee-ID absolute paths in 6 files
  (`cd /Users/...` -> `cd "$(dirname "$0")/.."` in the five launchers, `Path.home()` in `data_gen.py`) and an internal host name in the docs; verified: 0 occurrences in any pushed commit, 7 lines changed.
  The pre-scrub history exists only in the local branch `backup-before-scrub-2026-12-07` (**do not push it**). Never `git add -A`: untracked files include multi-gigabyte artifacts.
- **Only on this machine (too large for git, or gitignored):** `adapter_speed/artifacts/contextual_teacher_maps.pt` 3.2 GB (the dense per-template teacher), `contextual_teacher_calib.pt` 1 MB,
  `s1_noise_half_A.pt` / `_B.pt` 1.4 GB each, `s1_students.pt` and `s1_students_full.pt` 101 MB each, `s1_readout.pt` 68 MB, and the rest of `artifacts/` (36 GB in total, including layer-sweep erasers of up to 4.6 GB per file),
  plus `mnist/`, `training_artifacts/` (3 GB), `selective_tokens_artifacts/` (2.8 GB) and `results/wall_probe_features.npz` (182 MB). GitHub rejects files over 100 MB and Git LFS allows 2 GB per file,
  so the teacher maps and erasers need external storage (a decision for Itai). They can be regenerated: teacher maps (Finding 32, `CONTEXTUAL_ERASER.md` section 9), half teachers (`s1_noise_ceiling.py --stage fit`),
  students (`s1_stages.py --stage train --tag full`, `s1_readout_stages.py --stage train`).
- **Committed on 2026-12-07 so that nothing else is local-only:** the S1 training prompts `adapter_speed/data/multitask_v1_fit/fit_prompts.jsonl` (18 MB, public humor-dataset text), all S1 result JSONs
  (offline tables, the six behaviour files of the old m1), and the earlier uncommitted work of the repository (a separate commit, see `git log`).
- **Secrets:** a Hugging Face token is hardcoded in the untracked notebook `model_comparison_benchmark.ipynb`. It is not in the git history and the notebook was deliberately **not** committed. It should be rotated and
  replaced by an environment variable before that notebook is ever added.

## 19. Starting on a new machine (written 2026-12-07)

Read first, in this order: this file sections 1 (ground rules), 17 (chronological log, item 13 = what is proposed next) and 18 (what lives where); `FINDINGS_STRICT_ERASURE.md` Findings 34 and 35;
`TASKS.md` rows 9.7 to 9.19. Every number of sections 14 and 16 can be read from the pushed result files without running anything (`results/s1_readout_offline_*.json`, `results/contextual_runs/student_s1_full_m1_*.json`,
`python3 adapter_speed/s1_behave_summary.py`).

1. **Code and data:** `git clone https://github.com/ItaiSchwed/concept-correlation.git`. A fresh clone was tested on 2026-12-07: the 9 unit tests (`adapter_speed/s1_readout_test.py`) pass and both stage scripts import.
   The benchmark (`adapter_speed/data/multitask_v1/`) and the S1 training prompts (`adapter_speed/data/multitask_v1_fit/fit_prompts.jsonl`) are in git.
2. **Environment:** Python 3.9.6, torch 2.8.0, transformers 4.57.1, run on a Mac GPU (MPS: no float64 there). `requirements.txt` has no version pins; the exact package list of this machine is
   `adapter_speed/requirements_frozen_2026-12-07.txt` (161 packages).
3. **Base model:** SmolLM3-3B from Hugging Face, `adapter_speed/download_models.py` (not in git; needs network access and, if the hub asks, a login).
4. **Artifacts are NOT in git** (section 18). Anything new (a student, a diagnosis) needs the teacher. Either **copy** these from the old machine (about 6.2 GB: external drive, AirDrop or rsync), which also keeps the numbers
   comparable with the documents (a regenerated teacher or half teacher may differ slightly, GPU arithmetic is not bit-exact), into `adapter_speed/artifacts/`:
   `contextual_teacher_maps.pt` (3.2 GB), `contextual_teacher_calib.pt` (1 MB), `s1_noise_half_A.pt` and `s1_noise_half_B.pt` (1.4 GB each), `s1_students_full.pt` (101 MB, the old m1), `s1_readout.pt` (68 MB, optional).
   Or **regenerate** (times measured on this machine, 52 GB RAM):

   | what | command | time |
   |---|---|---|
   | dense per-template teacher + calibration | `sh adapter_speed/run_contextual_teacher.sh` (restartable) | about 3 h |
   | half-data teachers A / B (noise ceiling, reference rows) | `venv/bin/python -W ignore -u adapter_speed/s1_noise_ceiling.py --stage fit` | about 1 h |
   | old students m0 / m1 / m2, every token | `venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage train --tag full` (resumable) | about 1.4 h |
   | behaviour of m1 (six conditions) | `venv/bin/python -W ignore -u adapter_speed/s1_stages.py --stage behave --models m1 --tag full` | about 1 h |
   | readout student (the negative result) | `venv/bin/python -W ignore -u adapter_speed/s1_readout_stages.py --stage train`, then `--stage offline --split test` | about 1.4 h + 2 min |
5. **Not in git and not recoverable from it:** the chat history and the assistant's local memory notes (the technical state is in these documents; Itai's working rules are ground rules 1 to 9), the 86 gitignored
   log files in `results/` (the training curves are summarised in sections 13, 14 and 16), the large artifacts, and the notebook `model_comparison_benchmark.ipynb` with a hardcoded token (rotate it).
6. **Where we stopped:** section 17, item 13: diagnose the 1% failure offline, then the cached-state loop (section 7); waiting for Itai's choice between them.
