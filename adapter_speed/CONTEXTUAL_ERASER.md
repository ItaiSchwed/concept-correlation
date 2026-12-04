# Step 9: a contextual eraser distilled from a dense teacher

Design agreed with Itai on 2026-12-04, written before any run. Results go to `FINDINGS_STRICT_ERASURE.md` (Finding 32 onward) and `RESULTS_LEDGER.md`.
Model SmolLM3-3B, fp32, true greedy, MPS, humor concept, benchmark `data/multitask_v1`. Edits on prompt tokens only, prefill only.

## 1. Why this experiment

- Findings 1-6: the original autoencoder (1 annotation number + 2,047 rebuild numbers, trained against an adversary) erased nothing under a fresh probe; the closed-form rank-one map beat every trained version with less damage. The architecture was not the failure; the adversarial objective was (Findings 3, 5).
- Finding 29: the dense wall (a rank-one map per (layer, slot), all 36 layers, one prefill) erases the single-sentence answer (MCC 0.84 -> -0.06) and switches it (P(H) 0.00/0.00 and 1.00/1.00; random control inert).
- Findings 30-31: on the multi-task benchmark the per-(task, template) bank switches at L15 but zeroes weakly with a sparse wall; the shared bank (one map per aligned slot, no task or template selector) is weak (dense wall closes the detect gap by 0.04 against a control of +0.02; switching moves says-"Humorous" only 0.81 -> 0.91 / 0.75, interim).
  A **dense per-template wall on the multi-task benchmark was never run**: only single layers and the every-fifth-layer wall.
- Itai's proposal: no adversary. Use the dense erasers as a **teacher whose labels already proved themselves** and train **one network that produces the eraser from the token state and the layer**, so there are no slot keys and no task/template selector (context comes from the state).

## 2. What is learned

Teacher: per (layer l, slot s) a rank-one affine map `x' = x - (z - z*) d`, `z = (x - c) . d`, unit direction `d`, centre `c`, and calibrated targets `z*_01`, `z*_99` (a per-(layer, slot) logistic gives P(funny) = 1% / 99%; erase is `z* = 0`). Slots as in Finding 30. Pre-item tokens are unedited.

Student `S(x, l)`: input = token state `x` (output of block l, RMS-normalised, parameter-free) + a learned layer embedding. Output = `d_S` (unit), `c_S`, `z*_01,S`, `z*_99,S`. The edit stays exact and rank-one: `x' = x - (z_S - z*) d_S`.
**No learned decoder.** One humor coordinate plus 2,047 others is a change of basis, so reconstruction is exact by construction; a learned decoder could only add rebuild error that compounds over 36 layers.

Architecture (attention-like): a per-layer dictionary of K entries (key, direction, centre, two target scalars), initialised from the teacher's own per-slot maps by spherical k-means at that layer. The token state (plus layer embedding) is the query:
`a = softmax(q(x, l) . keys_l / tau)`; direction, centre and scalars are the same `a`-weighted mixtures (direction re-normalised). The state is both the data being edited and the input that selects the weights.

## 3. Training (supervised distillation, no adversary)

- Data: streamed from the frozen model on the teacher's fit prompts (27,000, disjoint from the evaluation items); all 36 layers captured at the slotted tokens; each token has its teacher map from its slot. No stored activations.
- Loss per (token, layer): `1 - cos(d_S, d_T)` plus the **edit loss** `|| (z_S - z*_S) d_S - (z_T - z*_T) d_T ||^2`, normalised per layer by the teacher edit energy, for `z*` in {erase, 1%, 99%} (the erase edit trains the zeroing, the two targets train the switch), plus a Huber loss on the target scalars.- **Held-out contexts.** One template per edited task (the highest template id of detect, compare, locate, transform, explain: 5 of 30) is excluded from the student's training. The teacher is still fitted on all 30, so a teacher exists on the held-out templates as an oracle,
  but the student never sees them. Generalisation is judged by **behaviour** (zeroing, switching) on held-out-template evaluation items, not by matching the teacher.
- **On-policy phase.** The teacher maps were fitted on raw states, but at inference every layer's input has already been edited by the layers below. A state-reading network is sensitive to that shift (static maps never read the state). Phase A trains on raw states; phase B continues on the states
  seen while the student's own wall is running (hook records the pre-edit state at each layer; the targets are the teacher's maps at the token's slot).

## 4. Ablation ladder (what does the context buy?)

| rung | variant | question |
|---|---|---|
| R0 | shared static bank (Finding 31) | the weak baseline, already measured |
| R1 | per-(task, template) dense teacher | the oracle: does a dense wall work on this benchmark at all? |
| R2 | student, layer only (static query) | one direction per layer |
| R3 | student, layer + state | the proposed model |
| R4 | student, layer + state + position-from-end | does the state know where it is? (the residual stream carries no explicit absolute position) |

Per-task directions beat the shared ones by only 0.01-0.02 AUC (Finding 31): if R3 does not beat R2, context adaptivity is not the missing piece and the teacher is.

## 5. Evaluation (free generation, prompt-only edits, same as Findings 30-31)

Evaluation items: detect 200 + compare 200 from `results/multitask_eval_ids.json` (+ explain 60 when time allows), split into seen-template items and held-out-template items. Per condition:
- **zeroing**: real vs random-direction control (same centres); detect accuracy, P(H | funny / plain), gap, share of answers changed vs raw, compare accuracy, valid JSON.
- **switching**: set to 1% and 99% (real vs control); P(H | funny / plain), says-"Humorous", follow rate.
- Reported next to: raw, teacher R1, shared bank R0, student R2/R3/R4. Every number with its n; no claim from a single run.
- Not run overnight: Luna-judged generation quality, held-out tasks, held-out phrasings beyond the 5 held-out templates, nonlinear (MLP) probe audit, other concepts. These stay open.

## 6. Kill and decision criteria (written before the runs)

1. **Teacher gate.** R1 (dense per-template wall, real) must close the detect gap to at most +0.10 (raw +0.25) with the random control within 0.05 of raw, OR switch (1%/99% says-"Humorous" at most 0.3 / at least 0.7 with control inert).
   If it does neither, there is nothing to distill: stop, report, do not train the student as a "solution".
2. **Student on seen templates** must reach at least 70% of the teacher's effect (gap closing and switching) to count as distillation.
3. **Generalisation** is claimed only if the student on held-out templates keeps at least 70% of its seen-template effect and beats R2 (layer-only) there; otherwise the result is "distillation works, context does not add".
4. Any control (random directions) moving the answer by more than 0.05 voids that comparison.

## 7. What can and cannot be claimed

Can: one network reproducing a working dense eraser from the token state and layer alone, and (if criteria 2-3 pass) generalising to held-out templates. Cannot: that humor information is deleted. Linear edits of this kind leave humor nonlinearly readable (Findings 14, 27);
the claim is behavioural control plus the linear coordinate removed, with an MLP probe audit still open. The student cannot beat its teacher where the teacher is defined; generalisation is the only thing it adds. Prompt-side only: generated tokens are never edited.

## 8. Implementation and run plan (overnight 2026-12-04)

See the status table at the end of this file (updated as stages finish).

## 9. Status and handoff (updated 2026-12-04 08:43; read this first in a new session)

| stage | script | status |
|---|---|---|
| T1 dense per-template teacher: fit all 36 layers, calibrate | `contextual_teacher.py --stage fit/calibrate` | **done** (`artifacts/contextual_teacher_maps.pt` 3.2 GB, `..._calib.pt`; git-ignored) |
| T2 teacher zeroing and switching, real vs control | `contextual_teacher.py --stage run` | **done**, Finding 32: gate passed on zeroing (gap +0.25 -> +0.05, control +0.24), partly on switching (1%: says H 0.35 vs threshold 0.3; 99%: 0.94; control not inert at large targets) |
| S0 student module: teacher loading, k-means dictionary, `Student` (static / state / state_pos), loss | `contextual_student.py --stage smoke` | **smoke passed** for all variants: forward + loss + backward on random states |
| S1 phase A training loop (raw states, streamed; template 5 excluded) | `contextual_student_stages.py`, `run_contextual_student.sh` | **running** `state` variant; checkpoint/resume every 10 batches; one-batch training check passed |
| S2 phase B on-policy training (states seen under the student's own wall) | same | not started; decide after phase A evaluation |
| S3 student wall hook + evaluation of R2/R3/R4, seen and held-out templates | `contextual_student.py --stage run` | implemented; not run yet; identity check is mandatory |
| D Finding 33+ and ledger/TASKS update | `FINDINGS_STRICT_ERASURE.md`, `RESULTS_LEDGER.md` | pending student runs |

Other results finished during this session, already documented: the shared-bank switching group (Finding 31, complete: the shared bank cannot switch the answer). Not done: Luna humor levels (the Luna calls failed repeatedly).

### What exists in `contextual_student.py`
`load_teacher()` (per layer: centre, direction, usable mask = strength > 0 and calibration a > 1e-3, targets `t01`, `t99` = (logit p - b) / a); `init_dictionary()` (spherical k-means, K = 64 per layer, over the teacher's usable slot directions, with cluster-mean centres and target scalars);
`Student(variant, dictionary)` (per-layer parameters `dirs`, `cens`, `t01`, `t99`, `keys`; layer embedding 32-d; query MLP 512 hidden to DQ = 128; `forward(x, layer, from_end)` returns `d` (unit), `c`, `t01`, `t99` as the softmax-weighted dictionary mixtures);
`edit_energy_loss`, `distill_loss` (erase edit + 0.5 x (1% edit + 99% edit) energy-normalised errors, + 0.2 x (1 - cos) + 0.1 x Huber on the target scalars, scalars scaled by the teacher's per-batch z std). Smoke passed forward/loss/backward on random inputs for all three variants. Phase A streams the frozen model over 22,500 fit prompts (templates 0–4), sampling up to 256 eligible tokens per layer per batch and checkpointing every 10 batches.

### Remaining stages (design decisions already made)
1. **Training data stream.** Implemented in `contextual_student_stages.py`: teacher fit prompts `data/multitask_v1_fit/fit_prompts.jsonl` (27,000), minus rows with `template_id == "5"` (held out for the student; the teacher still has template 5). Spans from `anatomy(tok, rows)`; length-sorted batches of 6;
   slots from `mt.RegionSlotter(layout, strict=False)` (as in `mt.fit_maps`); hooks on `model.model.layers[l]` capture the block outputs of all 36 layers; train on tokens with `slot != layout.null` and `teacher[l]["usable"][slot]`. Per captured batch: a random subset of layers (about 6) and about 3 inner steps on at most 3,000 tokens per layer. AdamW, lr about 2e-3 for dictionary and keys, 1e-3 for the query MLP and layer embedding. Budget about 1 hour per variant (one forward of 12 prompts about 1.5 s on MPS).
2. **Phase B (on-policy).** Install a student wall hook (below) that also records the pre-edit slotted states at sampled layers, and continue training on those states with the same teacher targets; the teacher maps were fitted on raw states, the student sees edited states at inference.
3. **Student wall hook** (prompt only, prefill only, same coverage as the teacher: tokens with a non-null slot from `RegionSlotter`): for each layer, `x' = x - (z_S - z*) d_S` with `z_S = (x - c_S) . d_S`, `z*` = 0 (erase), `t01_S`, or `t99_S`. For `state_pos` pass `from_end` (offset from the end of the unpadded prompt, as the slotter computes it).
   **Control**: the same hook with a fixed random unit direction per layer (seeded), same `c_S` and same numeric `z*`.
4. **Evaluation** with `ct.run_conditions` (writes `results/contextual_runs/<prefix><name>.json`; detect 200 + compare 200 from `mt.eval_rows()`): per variant (static, state, state_pos) erase, control, set 1%, set 99% (+ control at 1%/99% if time allows). Report seen templates vs template 5 using the same table code as Finding 32 (the script that built it is in this session's history; it is `tid(r) != '5'` on `row["template_id"]`), against raw, the teacher and the shared bank.
5. **Sanity checks to add before trusting a run**: (a) with `z* = z_S` the hook must reproduce raw generation exactly (identity); (b) the student's cosine to the teacher direction on seen slots after training (report it); (c) distillation loss per layer on seen vs template-5 tokens.
6. **Decision criteria** are in section 6 above; add the Finding 32 caveats: the teacher's 1% setting misses the 0.3 threshold (0.35) and the control is not inert at large targets, and template 5 is resistant even for the teacher (n = 41), so the held-out judgment compares student to teacher on the same template-5 items.

### Commands
```
venv/bin/python -u adapter_speed/contextual_student.py --stage train --variant state      # to write
venv/bin/python -u adapter_speed/contextual_student.py --stage run --variant state        # to write
sh adapter_speed/run_contextual_teacher.sh                                               # teacher chain (restartable)
```
Notes for the next session: the shell tool rejected one long command containing the word for removing information (false positive); put long text in files with the file tool. Keep tool calls short; two long planning turns in this session ended without output.

