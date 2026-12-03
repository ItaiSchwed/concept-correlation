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

## 9. Status

| stage | script | status |
|---|---|---|
| T1 dense per-template teacher: fit all 36 layers, calibrate | `contextual_teacher.py` | to do |
| T2 teacher zeroing and switching on the benchmark (real vs control) | `contextual_teacher.py --stage run` | to do |
| S1 student: distillation, phase A raw states | `contextual_student.py` | to do |
| S2 student: on-policy phase B | `contextual_student.py` | to do |
| S3 student evaluation R2/R3/R4, seen and held-out templates | `contextual_student.py --stage run` | to do |
| D  findings written | `FINDINGS_STRICT_ERASURE.md` Finding 32+ | to do |
