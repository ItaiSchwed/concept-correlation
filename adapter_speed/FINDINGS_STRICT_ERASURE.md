# Strict layer erasure: findings 24 onward

Continues `FINDINGS.md` (Findings 1–23). Separate file only to keep both under 600 lines. Model SmolLM3-3B, float32,
true greedy decoding, MPS, humor concept. Everything here uses the working definition agreed on 2026-11-29.

**Definition.** A layer is *erased* only if an independently fitted transformation is applied at every token position of
that layer, each adapted to its own position. Shared body erasers or last-token-only edits do not count (Findings 9, 15
are partial-position diagnostics under this definition). Endpoint: behavioral MCC of the first-answer-token decision
(`logit(Humorous) - logit(Not)`, sign = prediction), single layers and layer combinations, against a random-direction control.

**Estimator.** One rank-one, centered class-mean projection per (layer, slot): `x <- x - ((x - c) . d) d`, where `c` is the
midpoint of the two class means at that slot and `d` the unit class-mean difference. Fit on the train split only
(6,672 sentences), layer outputs captured on the same left-padded forward path the edit is applied on. Control: same `c`,
random unit `d`.

**Prompt anatomy.** Every prompt is `prefix (71 shared tokens) + sentence (variable) + template (12 shared tokens)`.
The last template token is the readout position. Prompts longer than 116 tokens are excluded, not left partly edited:
116 is the largest length with at least 20 examples per class at the top slot (after filtering the minimum is 27 per class
at every slot). Excluded: 328/7,000 train, 101 eval, **47/1,000 test (4.7%)**. Test n = 953.

---

## Finding 24: how a token is indexed decides whether the erasure works

A "token position" is ambiguous when the template floats. The template (and with it the readout token) sits at left
index `71 + len(sentence)`, so a map keyed by left index mixes template and sentence tokens. We compared four slot
definitions, each with one map per slot and 116 slots per layer:

| keying | prefix | sentence | template |
|---|---|---|---|
| `left` | left index | left index | left index |
| `end_aligned` | left | left | offset from the end |
| **`sentence_end`** | left | **offset from the end** | **offset from the end** |
| `all_end` | offset from the end | offset from the end | offset from the end |

Single-layer, all-position edit, test MCC (raw 0.838; random-direction control 0.83–0.85 in every cell):

| layer | `left` | `end_aligned` | `sentence_end` | `all_end` |
|---:|---:|---:|---:|---:|
| 35 | 0.390 | -0.104 | -0.104 | -0.104 |
| 30 | 0.481 | 0.000 | 0.000 | 0.000 |
| 25 | 0.500 | -0.021 | -0.021 | -0.100 |
| 20 | 0.395 | -0.015 | -0.023 | -0.005 |
| 15 | 0.540 | 0.083 | -0.047 | -0.069 |
| 10 | 0.518 | 0.602 | 0.596 | 0.155 |
| 5 | 0.777 | 0.822 | 0.811 | -0.022 |

Cumulative from L35 (30, 25, 20, 15, 10, 5 added in turn): `left` 0.303, 0.252, 0.186, 0.043, 0.011, 0.020; `end_aligned`
-0.067, -0.046, -0.103, -0.149, -0.142, -0.080; `sentence_end` -0.067, -0.057, -0.087, -0.115, -0.085, -0.022;
`all_end` -0.031, -0.136, -0.058, -0.040, 0.000, 0.000. Combination controls: 0.829–0.840.

Reading:
- `left` is a fitting artifact. The L35 gap to the earlier last-token result (MCC 0.01) is not the estimator: end-aligned,
  last-token-only at L35 gives MCC -0.114 with the rank-one map and 0.094 with a LEACE-like covariance-weighted
  projection (`diag_last_token_estimator.py`, fit on 3,000 train sentences). Left indexing blurs the readout token.
- `end_aligned` and `sentence_end` agree within 0.13 everywhere. L35 is bit-identical because it is the last layer: only
  the last token's state reaches the logits and every keying gives that token the same map.
- One layer anywhere in L35–L15 is already at chance. L10 is partial (0.60), L5 does nothing (0.81–0.82). Stacking layers adds
  nothing measurable on top of a single layer at chance (the small negative MCCs, -0.02 to -0.15, were not investigated).
- `all_end` is the only keying that "erases" L10 and L5, and Finding 25 shows that is damage.

**Decision.** `sentence_end` is the baseline eraser for a full layer from here on: it is the finest-grained keying that is
aligned to the readout and does not break the prompt.

Artifacts: `layer_token_eraser.py --keying {left,end_aligned,sentence_end,all_end}`; `results/per_token_layer_mcc*.json`.

## Finding 25: the `all_end` drop at L10 and L5 is damage (valid-response share)

Real greedy generation (max 8 new tokens) on a fixed 400-prompt random test subsample, answers parsed by the same
`parse_label` as the earlier sweeps. A single-layer edit at every position:

| edited layer | valid, `end_aligned` | MCC | valid, `all_end` | MCC |
|---:|---:|---:|---:|---:|
| none | 100% | 0.849 | 100% | 0.849 |
| 35 | 100% | -0.113 | 100% | -0.113 |
| 30 | 100% | 0.000 | 88.2% | 0.000 |
| 25 | 100% | -0.031 | 92.2% | -0.123 |
| 20 | 100% | -0.028 | 99.3% | -0.038 |
| 15 | 100% | -0.038 | 94.0% | 0.004 |
| 10 | 100% | 0.598 | 92.2% | 0.152 |
| 5 | 100% | 0.832 | 86.0% | 0.049 |

`end_aligned` (and `sentence_end`, same slots for the template) never breaks the answer format: at L35–L20 the model flips to "Not"
for 95–100% of prompts. Under `all_end` 7–14% of outputs at L30, L25, L15, L10, L5 are not an answer (`Neljiojokelok`, French text, "I'm sorry,
I can't perform", "Humunny"). Each `all_end` slot mixes prefix, sentence and template tokens, so the class-mean difference there is
dominated by token identity, not humor. The random-direction control cannot rule this out (it is not damage-matched).
The valid share is a lower bound on damage: a garbled state can still emit a valid "Not". Generation MCC agrees with the
logit readout (`end_aligned` L35: -0.113 vs -0.104).

Artifacts: `layer_token_validity.py`, `results/per_token_validity.json`.

## What is not established (as of Finding 25)
- Linear edit only. Findings 13–14 say an MLP still reads humor after the earlier walls; not yet checked for `sentence_end`.
- One concept, one model, one prompt template. 4.7% longest test prompts excluded.
- Behavior is the first answer token plus an 8-token greedy continuation on 400 prompts.
- Combination maps are fit on clean activations, not refit sequentially.

---

## Finding 26: the concept is readable almost everywhere but used at three tokens (all 36 layers x 116 slots)

One `sentence_end` eraser per (layer, slot): 36 x 116 = 4,176 rank-one maps fit on the 6,672-sentence train split (support per
slot 32 plain / 27 funny at minimum; the single-layer maps equal the earlier 7-layer artifact, cosine 1.0). Scripts and
arrays: `flow_cells.py`, `results/flow_cells_{read,use}.npz`; figures `results/figures/flow_cells_{maps,row_column,sentences}.png`.
Token axis below = offset from the end of the prompt (0 = readout token; template = 0..11).

**Read map** (held-out AUC of the cell's own direction, 953 test prompts; 2 slots with under 10 test prompts per class masked):
readout token 0.936 (L0), 0.981 (L5), 0.988-0.991 (L10-L25), 0.985 (L35); template mean 0.906 (L0) -> 0.98 (L20+); sentence mean
0.78 (L0) -> 0.93 (L10-L30), 0.875 (L35). The 71 prefix tokens are identical in every prompt, yet read AUC is 0.5 up to token
~45 and 0.55-0.62 for tokens 46-70. Probably a numerical, padding-dependent length leak; unverified (the step is sharp, not gradual).

**Use map** (effect of erasing ONE cell on `logit(Humorous) - logit(Not)`, raw minus edited; 40 prompts, 20 per class, evenly
spaced over the length distribution, one unpadded prompt per forward pass; cells with under 5 prompts masked). The fast path
(cache the raw layer states, edit one cell, run only the layers above) equals the full hook path to 5 decimals on 6 test cells.

| layer | readout cell alone | whole layer (row) | sum of single cells | random-direction control (row) |
|---:|---:|---:|---:|---:|
| 35 | 4.26 | 4.26 | 4.26 | 0.00 |
| 30 | 3.73 | 3.83 | 3.87 | 0.00 |
| 25 | 3.39 | 3.52 | 3.60 | 0.00 |
| 20 | 2.59 | 4.04 | 4.30 | 0.01 |
| 15 | 0.05 | 4.14 | 3.97 | 0.01 |
| 10 | -0.01 | 1.24 | 1.22 | 0.00 |
| 5 | 0.00 | 0.09 | 0.15 | 0.00 |

(funny prompts; plain prompts mirror it with the opposite sign, e.g. -2.29 at L35.) Reading:
- Only three of the 12 template tokens carry a used effect: offset 0 (readout token; max 4.32 at L34), offset 8 (2.75 at L15)
  and offset 4 (1.48 at L19); the other nine are at most 0.14. By the token listing these are the final `\n`, `<|im_end|>`
  and the `\n` after `assistant` (offsets read from tick positions, confirm before quoting).
- Depth moves the used site: L35-L20 use the readout token; at L15 the readout cell is 0.05 and the effect sits in the offset-8
  and offset-4 tokens plus the end of the sentence; L10 is partly sentence tokens; L5 has no cell above noise.
  A faint band near L12-L14 spans the sentence tokens.
- Single-cell effects are additive per layer (sum within 7% of the whole-layer effect at every layer), so there is no
  compensation between cells inside one layer.
- Read vs use: the concept is linearly readable at nearly every template cell from L5, but only these three tokens are used.

Not established: 20 + 20 prompts (no confidence intervals); the long-sentence slots rest on very few prompts.

## Finding 27: after the `sentence_end` edit, linear probes are at chance and an MLP still reads humor

Last-token state at the edited layer (and at L35 with the edit upstream), fresh probes fit on 3,000 edited train sentences
and scored on the 953 held-out test sentences. Ridge: StandardScaler + Ridge(100). MLP: standardized, clipped at +-8, one hidden
layer of 128, alpha 0.1, early stopping, mean of 3 seeds (AUC SD under 0.001). Controls: random-direction edit with the same
centers. Raw states: ridge 0.998-0.9998, MLP 0.997-0.999 at every site.

| edited layer | ridge AUC at that layer (real edit) | MLP AUC / MCC | ridge AUC, control | ridge AUC at L35 | MLP AUC at L35 |
|---:|---:|---:|---:|---:|---:|
| 35 | 0.511 | 0.997 / 0.962 | 0.999 | 0.511 | 0.997 |
| 30 | 0.516 | 0.997 / 0.972 | 1.000 | 0.977 | 0.995 |
| 25 | 0.503 | 0.998 / 0.975 | 1.000 | 0.990 | 0.996 |
| 20 | 0.508 | 0.998 / 0.972 | 1.000 | 0.997 | 0.996 |
| 15 | 0.545 | 0.998 / 0.961 | 0.999 | 0.998 | 0.997 |
| 10 | 0.563 | 0.998 / 0.964 | 0.999 | 0.998 | 0.998 |
| 5 | 0.517 | 0.997 / 0.946 | 0.999 | 0.999 | 0.998 |

- The edit removes linear readability at the edited layer (ridge 0.50-0.56) and the control does not (0.999+).
- The MLP reads humor from the edited state at 0.997-0.998 AUC (MCC 0.95-0.98): the erasure is behavioral and linear, not
  informational, as in Finding 14 for the earlier walls.
- Linear readability returns downstream: at L35, ridge AUC is 0.977 after an L30 edit and 0.99+ after L25 and lower, while the
  behavioral MCC is at chance for L30-L15 (Finding 24). The model rebuilds linearly readable humor at the last layer without
  using it for the answer token, so linear readability at the last layer does not imply use.

Artifacts: `layer_token_probe.py`, `results/per_token_probe.json`.

---

## Finding 28: setting a whole layer to P(funny) = 99% or 1% switches the answer at L35-L20

**Step 2 is closed by this finding.** Step 2 (switch test), strict form: one layer at a time, every slot edited separately in the `sentence_end` manner,
`x <- x + (z* - z) d` per slot, where `z* = (logit p - b) / a` from a per-cell 1-D logistic calibration (class-balanced,
fit on 6,672 train projections of the unedited layer). `z* = 0` is plain erasure. Slots 0-70 (the identical prefix) carry no
humor information, so they have no calibration and are left unedited here. Control: a random unit direction with the same
centers, set to the same numeric `z*`. Test n = 953 (4.7% longest excluded); raw P(Humorous) = 0.92 on funny, 0.06 on plain.
Calibrated targets at the readout slot, e.g. L35: plain mean -4.75, funny mean +9.93, `z*` at 1%/50%/99% = -8.73/+1.65/+12.02.

| edited layer | set 1%: P(H) funny / plain | set 99%: P(H) funny / plain | follow-MCC (control) | valid answers at 1% / 99% |
|---:|---:|---:|---:|---:|
| 35 | 0.00 / 0.00 | 1.00 / 1.00 | 0.999 (-0.009) | 100% / 100% |
| 30 | 0.00 / 0.00 | 1.00 / 1.00 | 1.000 (+0.002) | 100% / 100% |
| 25 | 0.00 / 0.00 | 1.00 / 1.00 | 1.000 (+0.005) | 100% / 100% |
| 20 | 0.00 / 0.00 | 1.00 / 1.00 | 0.999 (+0.024) | 100% / 100% |
| 15 | 0.03 / 0.02 | 0.98 / 0.98 | 0.954 (+0.009) | 100% / 100% |
| 10 | 0.65 / 0.06 | 0.94 / 0.68 | 0.527 (-0.006) | 100% / 100% |
| 5 | 0.82 / 0.06 | 0.93 / 0.16 | 0.112 (+0.034) | 100% / 100% |

Follow-MCC = MCC between the requested setting (1% -> 0, 99% -> 1) and the model's answer, pooled over all test prompts.
Validity: greedy generation on a 400-prompt subsample, same parser as Finding 25; the random-direction control also stays 100% valid.

- At L35-L20 the answer follows the setting for every prompt, funny or plain: the concept is a switch, not just an erase.
  The random-direction control with the same numeric target does nothing (follow-MCC within 0.03 of 0), so the effect is the
  humor direction, not the size of the edit.
- L15 still follows (0.954). L10 is partial and asymmetric: turn-off leaves 65% of funny prompts "Humorous", turn-on flips only
  68% of plain ones. L5 does not follow (0.112), matching its absence from the use map (Finding 26).
- The generated answers stay valid in every condition, so the switch is not achieved by breaking the output.
- Setting 50% is not neutral for the answer: at L35 it gives P(H) 0.15 funny / 0.32 plain (the calibration midpoint is not
  the readout's decision boundary). Dose curve (P(Humorous) over all 953 test prompts, 29.7% funny, at 1/10/50/90/99%): L35 0.00/0.00/0.27/0.94/1.00,
  L30 0.00/0.00/0.45/1.00/1.00, L25 0.00/0.00/0.69/1.00/1.00, L20 0.00/0.01/0.47/0.96/1.00, L15 0.02/0.19/0.53/0.85/0.98,
  L10 0.23/0.32/0.47/0.63/0.76, L5 0.28/0.31/0.33/0.35/0.39. The curve is monotone at every layer and steepest between 10% and 90%
  at L35-L20; the L5 curve is nearly flat.
- Finding 17 (old shared-body erasers, targets at class means) found the switch rarely selective. With a map at every slot and
  calibrated targets the switch is selective down to L15.

Not established: only the first answer token is read for the dose curve; one concept, one model; the prefix is unedited by
construction; the edits are large (targets beyond the class means at the late layers).

Artifacts: `layer_token_switch.py`, `results/switch_calibration.npz`, `results/per_token_switch.json`, `results/per_token_switch_validity.json`.

---

## Finding 29: a dense wall (all 36 layers, every prompt slot, one prefill) erases and switches the single-sentence answer

Recorded 2026-12-04 (the experiments ran 2026-12-03, `dense_wall.py`, `dense_wall_switch.py`). Same single-sentence detect setup as Findings 24-28 (prefix 71 + sentence + 12-token
template, readout = last template token), the `sentence_end` maps of `flow_cells.py` (36 layers x 116 slots, one rank-one map each), applied **jointly at every layer L0-L35** in
one prefill. Prefix slots (identical in every prompt) are unedited; decode steps are never edited. Test n = 953 (47 longest excluded). Control: a random-direction wall with
the same centers (zeroing) or the same numeric targets (switching).

**Zeroing** (first-answer-token decision, `results/dense_wall_model.json`):

| condition | valid MCC | F1 | says "Humorous" | answers flipped vs raw |
|---|---:|---:|---:|---:|
| raw | 0.836 | 0.885 | 31.7% | - |
| dense wall, humor directions | **-0.055** | 0.209 | 21.5% | **40.8%** |
| dense wall, random directions | 0.826 | 0.879 | 31.7% | 0.6% |

**Switching** (per-(layer, slot) calibration, every slot set to P(funny) = 1% or 99% at all 36 layers; `results/dense_wall_switch_readout.json`, `..._generation.json`):

| condition | readout n=953: P(H) funny / plain | MCC | greedy generation n=400, 12 new tokens: P(H) funny / plain | valid answers |
|---|---:|---:|---:|---:|
| raw | 0.915 / 0.064 | 0.836 | 0.955 / 0.073 | 100% |
| wall set to 1% | **0.000 / 0.000** | 0.000 | 0.000 / 0.000 | 100% |
| wall set to 99% | **1.000 / 1.000** | 0.000 | 1.000 / 1.000 | 100% |
| random wall, 1% target | 0.703 / 0.013 | 0.763 | 0.714 / 0.014 | 100% |
| random wall, 99% target | 0.781 / 0.093 | 0.688 | 0.795 / 0.094 | 100% |

- The wall removes the model's own discrimination (MCC 0.84 to -0.06) and, when set, replaces it completely: the answer is constant and equals the requested setting for every
  prompt, funny or plain. MCC is 0 in both switched conditions only because the output is constant; in generation the follow-MCC with the setting is 1.0 at 99% (undefined at 1%, where every answer is "Not").
- The random wall is **not fully inert at large targets** (MCC 0.69-0.76 instead of 0.84): a 99%/1% target is a large edit even in a random direction. The real-minus-control gap
  is the evidence for the humor direction, not the absolute control value.
- Contrast with Finding 28: a single layer already switched at L35-L20 there. The dense wall is the first time the whole network was edited; it is a stronger statement
  about the prefill pass, not about free generation (12 new tokens, answer first).

Not established: this is the one-context setup (fixed prefix, fixed suffix, one template) with the answer token inside the edited prefill. Finding 30 is the same family of edits on
varied tasks and templates, and Finding 31 the shared bank.

Artifacts: `dense_wall.py`, `dense_wall_switch.py`, `queue_dense_wall.sh`, `results/dense_wall_*.json`, `results/dense_wall_switch_calibration.npz`.

---

## Finding 30: on the multi-task benchmark the per-(task, template) strict bank switches the answer at L15 in free generation, but zeroing barely moves it

Recorded 2026-12-04 (runs 2026-12-03, `multitask_erase.py`, `multitask_report.py`). Benchmark `data/multitask_v1` (SmolLM3-3B, fp32, greedy, MPS), prompts as the model sees them (system `/no_think` +
user prompt with the JSON-format instruction; the model writes `reasoning` first, then the answer, up to 220 new tokens).

**Bank.** One rank-one class-mean map per (layer, slot): item slots keyed by (task, offset from the item end), post-item slots by (task, template, offset from the prompt end); tokens
before the item are not edited (causal: they cannot depend on the item). Label = the item text is humorous (compare: homogeneous pairs; transform goal and produce style are
decorrelated from the label). Fit pool 27,000 prompts disjoint from the evaluation items, rendered in all 30 edited templates (produce has no humorous item and is not edited).
Edits in prefill only, never on generated tokens. Layers 35, 30, 25, 20, 15, 10, 5. Eval: detect 200, compare 200, locate/transform/explain 60 each (shuffled ids,
`results/multitask_eval_ids.json`); detect/compare/explain scripted, locate/transform judged by Luna (`luna_judge.py`), deltas with 95% paired bootstrap intervals.
This is a **task- and template-specific bank, not a shared one.**

**Zeroing** (`results/multitask_zeroing_table.md`; raw: detect 0.655, compare 0.570, locate 0.400, transform 0.633, explain mechanism 0.367, valid JSON 0.998; detect P(H | funny / plain) 0.92 / 0.67):

| condition | detect acc (delta) | detect P(H) funny / plain | compare | locate (Luna) | transform (Luna) | explain mech | valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| single L35 / L30 / L25 / L20 | 0.655 / 0.655 / 0.650 / 0.640 (all within 0.015) | 0.92/0.67 ... 0.91/0.69 | within 0.01 | +0.00 ... +0.03 | +0.00 ... +0.03 | 0.367 | 0.998 |
| single L15 | 0.615 (-0.040 [-0.07, -0.01]) | 0.91 / 0.74 | 0.580 | 0.417 | 0.633 | 0.383 | 0.998 |
| wall L35-L15 | 0.615 (-0.040) | 0.93 / 0.77 | 0.590 | 0.467 (+0.067 [+0.02, +0.13]) | 0.700 | 0.367 | 1.000 |
| wall L35-L10 | 0.595 (-0.060 [-0.10, -0.02]) | 0.92 / 0.80 | 0.585 | 0.467 | 0.733 (+0.100 [-0.02, +0.22]) | 0.333 | 0.997 |
| **wall L35-L5** | **0.575 (-0.080 [-0.12, -0.04])** | **0.88 / 0.80** | 0.590 | 0.467 (+0.067) | 0.667 | 0.333 (-0.033 [-0.08, 0.00]) | 0.995 |
| random controls (all 9) | within 0.005 of raw | 0.92 / 0.66-0.67 | 0.565-0.570 | within 0.017 | within 0.017 | 0.367 | 0.995-0.998 |

- Zeroing leaves the model close to raw. The only systematic move is on detect: the sparse wall L35-L5 closes the funny/plain gap from +0.25 to +0.08 (mostly P(H | plain) rising 0.67 to 0.80),
  accuracy -8 points. Compare, explain (mechanism accuracy) and locate/transform (Luna) do not move beyond their intervals (locate and transform drift up by 0.03-0.10, the wrong direction for an eraser).
- **Mechanism, not a defect of the maps.** An edit at the output of block L changes the prompt's K/V only for blocks above L; at L35 there are none, so a single-layer L35 edit cannot reach generated tokens at all,
  and generated tokens at blocks <= L keep reading the raw cache. Single-layer nulls at L35-L20 are what this predicts (the Finding 24-28 setup never met this because its readout token sat inside the edited prefill).

**Switching** (calibrated 1% / 99% per slot, single layers; detect n = 200, explain n = 60; control = random direction, same numeric targets). Raw: P(H) funny / plain 0.92 / 0.67, says "Humorous" 81%, compare 0.570, valid 0.998.

| layer | set 1%: P(H) funny / plain | set 99%: P(H) funny / plain | control 1% / 99% (funny / plain) | compare acc at 1% / 99% | valid JSON at 1% / 99% |
|---:|---:|---:|---:|---:|---:|
| 35 | 0.92 / 0.68 | 0.92 / 0.67 | 0.90/0.67, 0.91/0.68 | 0.570 / 0.565 | 0.979 / 0.926 |
| 30 | 0.90 / 0.68 | 0.91 / 0.68 | 0.89/0.69, 0.90/0.67 | 0.580 / 0.575 | 0.983 / 1.000 |
| 25 | 0.93 / 0.70 | 0.93 / 0.64 | 0.89/0.67, 0.93/0.67 | 0.575 / 0.580 | 0.955 / 0.983 |
| 20 | 0.90 / 0.63 | 0.92 / 0.70 | 0.91/0.68, 0.92/0.70 | 0.610 / 0.580 | 0.957 / 0.967 |
| **15** | **0.25 / 0.09** | **1.00 / 1.00** | 0.92/0.67, 0.93/0.68 | 0.590 / 0.515 | 0.938 / 0.962 |
| 10 | 0.62 / 0.37 | 0.98 / 0.96 | 0.95/0.77, 0.95/0.73 | 0.540 / 0.520 | 0.993 / 0.998 |
| 5 | 0.87 / 0.64 | 0.95 / 0.84 | 0.92/0.71, 0.91/0.68 | 0.540 / 0.525 | 0.986 / 0.991 |

- **At L15 a single layer switches the detect answer in free generation:** to 17% says-"Humorous" at 1% and 100% at 99%, for funny and plain prompts alike (P(H) is no longer informative), while the random-direction control with the same target does nothing. Replies stay valid (0.94-0.96).
- L10 is partial (0.51 / 0.97 says-"Humorous"), L5 weak, and L35-L20 null (the mechanism note above). This reverses the order of Finding 28, where L35-L20 switched best: with generated tokens in play, the switch layer must be early enough
  that blocks above it carry the edit into the cache.
- Explain's claim of a mechanism (raw 1.00 for both humorous and "none" items) moves at L30-L20 at the 1% setting (funny 0.86 / 0.62 / 0.78, none 0.60 / 0.90 / 0.90) but not selectively; at L15 it is 0.48 (funny) / 0.20 (none) at 1%, 0.92 / 0.90 at 99%.
- Compare accuracy drops to 0.515-0.520 when both texts are pushed to "funny" at L15-L10 (the answer needs a relative judgment).

Not established: the Luna humor-level ratings of transform outputs under switching (the code exists in `multitask_report.py --stage table`, but no switching table was found in `results/` when this was written); dose curves; other tasks' behavior under switching (locate/produce/transform) and any
shared-across-tasks bank. The next finding is the shared bank.

Artifacts: `multitask_erase.py`, `multitask_prompts.py`, `multitask_report.py`, `results/multitask_runs/*.json`, `results/multitask_zeroing_table.{md,json}`, `results/multitask_eval_ids.json`, `results/luna_judge/mt_*.json`.

---

## Finding 31: one shared bank for all tasks and phrasings (no task or template selector) separates humor poorly on held-out prompts and does not erase generation

Recorded 2026-12-04 (`global_erase.py`, `global_diagnose.py`, `global_run.py`, `global_report.py`; data `produce_pairs.py`). **Status: complete** (zeroing and all 16 switching conditions finished 2026-12-04; Luna humor levels never produced, see "Not recorded").**

**What was asked (Itai, 2026-12-03/04).** One set of erasers: one eraser per aligned token position and layer, fitted jointly on all tasks and all phrasings, applied to *every* prompt token including the instruction
(the instruction of produce asks for a joke, so it carries the humor signal the generation needs). No task-specific or template-specific maps, no mapping between task-specific erasers. Verify it by zeroing and by on/off switching before any held-out-task or
held-out-phrasing test.

**Data added.** The produce task has no humorous item (the humor is in the instruction), so a paired set was built (`data/multitask_v1/produce_instruction_pairs_*.jsonl`, `produce_pairs.jsonl`): the same setup asked once for a funny punchline
(real produce templates, `schema.STYLE` mechanism) and once for a plain literal continuation (neutral twins of the six templates, same slot structure). Luna wrote 160 pairs (five batches; batches 4-5 under a diversity brief written after I read 20 random pairs of batches 1-3 myself: neutral outputs often add new details or entities, funny outputs lean on personification and a workplace register). An Opus review was also run on a 10-pair sample, **but only 4 of those 10 pairs were rows of the file; I wrote the other 6 myself, so that review says nothing about the data and is not relied on anywhere.** 151 pairs kept (9 dropped: mechanism outside the benchmark's eight). Annotation is model-only (Luna's own check of each output agreed with the intended label on every kept row; it was not a fully separate blind pass for every batch). Prompts are re-rendered programmatically; `max_words` follows the
benchmark rule; templates assigned round-robin. 30 pairs held out for evaluation, 121 for the fit (rendered in all six templates). Digits: 0 in either arm. A bag-of-words probe on the *outputs* separates the arms at AUC 0.98 (funny vs literal register: the concept itself, not a
leak, since the eraser sees prompts only and the setups are identical within a pair).

**Bank.** Fit set 7,452 prompts (1,200 per edited task: 100 per (template, label) from the Step 7 pool, plus the 1,452 produce-pair prompts), 50% humor label in every task; label = the item is humorous (detect, compare, locate, transform, explain) or the instruction asks for humor (produce).
Slots by layout (no task id, no template id):

| layout | edited region keys | caps (tokens) |
|---|---|---|
| `structured` | instruction before the item: offset from the start of the user message; item: offset from the item end; everything after the item (format instruction, chat tail): offset from the sequence end | pre 44, item 55, post 146 (245 slots) |
| `user_end` (baseline) | every user-message token: offset from the sequence end | 186 slots |

System tokens (identical in all prompts, no contrast possible) are never edited. All 36 layers fitted in one pass; per-(slot, task, label) sums saved (`artifacts/global_moments.pt`, 1.5 GB, git-ignored) so every estimator is computed offline.
Eval: 386 prompts (14 longer than a fitted block dropped): detect 120, compare 92, locate 40, explain 34, transform 40, produce 60 (30 held-out pairs x 2 arms).
Switching targets are the class-mean levels (+-half the task-averaged class gap along the direction), not a per-slot logistic: pooled across tasks the logistic is diluted at instruction slots, where only produce carries a contrast.

**Estimators (from the same moments).**
- `mean`: task-averaged raw class-mean difference. The first bank; a task with a large contrast dominates (produce does).
- `unit`: task-averaged **unit** class-mean differences; every voting task counts equally.
- `own`: a direction per (slot, task): the upper bound of a task-specific rank-one eraser, *not* a shared bank.

**Held-out slot diagnostic** (`global_diagnose.md`; 1,555 held-out prompts: rows whose item text never occurs in the fit, plus the held-out produce pairs in all six templates; AUC of the slot coordinate vs the humor label, mean over slots with >= 5 per class per task):

| estimator, layout, layer | detect | compare | locate | transform | explain | produce (item+post) | produce (instruction) |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean, structured, L20 | 0.569 | 0.548 | 0.547 | 0.539 | 0.593 | 0.960 | 0.983 |
| unit, structured, L20 | 0.615 | 0.610 | 0.580 | 0.586 | 0.627 | 0.934 | 0.979 |
| own (per task), structured, L20 | 0.627 | 0.620 | 0.586 | 0.604 | 0.621 | 0.995 | 0.983 |
| unit, structured, L35 / L5 | 0.581 / 0.596 | 0.567 / 0.604 | 0.556 / 0.567 | 0.557 / 0.597 | 0.587 / 0.607 | 0.901 / 0.912 | 0.955 / 0.969 |
| unit, user_end, L20 | 0.584 | 0.588 | 0.571 | 0.570 | 0.576 | 0.907 | 0.830 |

- **`mean` was dominated by produce** (0.96-0.98 on produce, 0.54-0.59 on the item-humor tasks at L20); `unit` fixes most of that, and **`own` is only about 0.01-0.02 better than `unit` on the five item-humor tasks**: the tasks' humor directions at a slot largely agree, so a shared direction costs little in separability.
- **Separability per slot is low for item humor even with task-specific directions (0.58-0.63).** Most slots (format boilerplate, chat tail, early item tokens) carry little humor signal alone; this metric is a poor predictor of an edit's cumulative effect.
- `structured` beats `user_end` in separability at every layer (largest at the instruction slots, L20: produce instruction 0.983 vs 0.892 for `mean`, 0.979 vs 0.830 for `unit`).
- Pre-item slots are not noise even for tasks whose instruction is label-independent: transform templates put `{keep}` (keep-words derived from the text) before the item, a real label-correlated signal; each pre direction is therefore a mixture of produce's instruction contrast and transform's keep-word contrast.

**Zeroing, free generation** (`unit`; `results/global_runs_unit/`; detect P(H) = P("humorous") given funny / plain gold; "answers changed" = share of detect answers different from raw):

| condition | detect acc | P(H) funny / plain | gap | answers changed | compare | locate (script) | explain mech | explain claims funny / none items | valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 0.642 | 0.91 / 0.69 | +0.22 | - | 0.576 | 0.275 | 0.412 | 1.00 / 1.00 | 1.000 |
| dense wall (36 layers), humor directions | 0.625 | 0.92 / 0.74 | +0.18 | 0.10 | 0.609 | 0.225 | 0.382 | 1.00 / 1.00 | 1.000 |
| dense wall, random directions | 0.650 | 0.91 / 0.67 | +0.24 | 0.03 | 0.587 | 0.325 | 0.412 | 1.00 / 1.00 | 0.997 |
| sparse wall (every 5th layer 5-35) | 0.633 | 0.94 / 0.74 | +0.20 | 0.06 | 0.630 | 0.225 | 0.382 | 1.00 / 1.00 | 0.995 |
| sparse wall, random | 0.633 | 0.91 / 0.70 | +0.21 | 0.03 | 0.587 | 0.300 | 0.412 | 1.00 / 1.00 | 0.997 |
| L35 only / L20 only | 0.642 / 0.642 | 0.91 / 0.69 each | +0.22 | 0.00 / 0.02 | 0.565 / 0.576 | 0.275 / 0.250 | 0.412 | 1.00 / 1.00 | 1.000 / 0.995 |
| dense wall, `user_end` baseline | 0.600 | 0.89 / 0.76 | +0.13 | 0.12 | 0.554 | 0.175 | 0.382 | 0.97 / 1.00 | 0.995 |
| dense wall, `user_end`, random | 0.667 | 0.91 / 0.63 | +0.28 | 0.04 | 0.565 | - | - | - | 0.997 |

- **The shared bank does not erase in free generation.** The dense wall moves the detect gap by 0.04 (control: +0.02, i.e. the other way) and changes 10% of the answers (control 3%); the sparse wall and the L35 / L20 singles are indistinguishable from raw (the singles are a predicted null: the K/V mechanism in Finding 30).
  Compare, locate, explain, claims and validity do not move beyond control noise (n = 40-120; +-0.04 to +-0.1).
- **Compared with the per-(task, template) bank (Finding 30)** at the same kind of wall: the sparse wall L35-L5 there closed the detect gap from +0.25 to +0.08; here from +0.22 to +0.20. The shared bank is weaker. The `user_end` baseline is the strongest of the shared variants on zeroing (gap +0.13, 12% changed)
  although its held-out separability is the worst, so separability and the cumulative effect do not rank the layouts the same way. Against its own random control (+0.28) the `user_end` real wall closes the gap by 0.15 (structured: 0.06 against its control +0.24); still small next to Finding 29 (MCC 0.84 to -0.06) and Finding 30's sparse wall (0.17).
- The single-sentence dense wall (Finding 29) erased completely (MCC 0.84 to -0.06). What differs between that and these runs: a single fixed context, the answer token inside the edited prefill (no generated tokens before the readout), first-token readout.

**Switching** (shared `unit` bank, targets = class-mean levels; all 16 conditions finished; detect n = 120, compare n = 92; raw: P(H) funny / plain 0.91 / 0.69, says "Humorous" 0.81, compare 0.576; `results/global_runs_unit/{funny,plain}.structured.*`):

| edit | set funny: P(H) funny / plain, says H | set plain: P(H) funny / plain, says H | random control funny / plain (says H) |
|---|---:|---:|---:|
| dense wall (36 layers) | 0.98 / 0.81, 0.91 | 0.79 / 0.70, 0.75 | 0.89 / 0.69 (0.80), 0.91 / 0.70 (0.82) |
| sparse wall (every 5th layer 5-35) | 0.95 / 0.78, 0.88 | 0.88 / 0.69, 0.79 | 0.91 / 0.67 (0.80), 0.91 / 0.70 (0.82) |
| L15 only | 0.92 / 0.72, 0.83 | 0.86 / 0.63, 0.76 | 0.89 / 0.67 (0.79), 0.91 / 0.67 (0.82) |
| L10 only | 0.94 / 0.72, 0.84 | 0.88 / 0.69, 0.79 | 0.91 / 0.69 (0.81), 0.89 / 0.67 (0.79) |

- **The shared bank cannot switch the answer.** The best case (dense wall) moves says-"Humorous" to 0.91 / 0.75 (raw 0.81); the per-template bank of Finding 30 reached 0.17 / 1.00 at a single layer (L15), and the dense per-template teacher (Finding 32) 0.35 / 0.94. Controls stay at raw (0.79-0.82). Validity 0.99-1.00 throughout.
- Luna humor levels of produce and transform outputs were scripted (`global_report.py`) but never produced a table (the Luna calls kept failing); not recorded.

**What this does and does not establish.**
- Established: with one rank-one class-mean map per aligned slot and layer, fitted jointly on all tasks and phrasings, the held-out per-slot separability of item humor is 0.57-0.63 and the zeroing of free generation is at control level at every wall tried.
- Not established: that *no* shared eraser exists; that directions must differ per context (the evidence is a difference between this bank and the per-template bank, which also differ in fit pool size, in 36 vs 30 context groups and in calibration; per-template `own` directions were never
  measured); that the failure is in the direction rather than in the generation-side recomputation (free generation lets unedited generated tokens re-read the cleaned cache, and Finding 14/27 show an MLP still reads humor after a linear edit); anything about held-out tasks or phrasings (not run);
  anything on the instruction axis beyond produce (the other tasks' instructions have no humor-neutral twins, so their instruction slots have no contrast to learn).

Artifacts: `global_erase.py`, `global_diagnose.py`, `global_run.py`, `global_report.py`, `data/build/produce_pairs.py`, `data/multitask_v1/produce_pairs.jsonl`, `results/global_diagnose.{md,json}` (`..._v0_mean_only.*`: the first `mean`-only run),
`results/global_runs_unit/*.json`, `results/global_fit.log`, `artifacts/global_moments.pt` and `artifacts/global_bank_unit.pt` (git-ignored; rebuild with `global_erase.py --stage fit` then `--stage bank`).


---

## Finding 32: a dense per-(task, template) wall on the multi-task benchmark closes the detect gap (the teacher gate of Step 9 passes on zeroing, only partly on switching)

Recorded 2026-12-04 (`contextual_teacher.py`, `run_contextual_teacher.sh`; design `CONTEXTUAL_ERASER.md`). The Finding 30 bank (one rank-one class-mean map per (layer, slot); item slots by (task, offset from item end), post slots by (task, template, offset from end); pre-item tokens unedited) fitted at **all 36 layers**
on the same 27,000 fit prompts (3.2 GB of maps, `artifacts/contextual_teacher_maps.pt`; calibration `contextual_teacher_calib.pt`: per-(layer, slot) logistic, median a 8.8-12.1 at L0-L5, no slot with a <= 0), applied as a wall at every layer, prompt tokens only, prefill only. Evaluation = the Finding 30 items, detect 200 + compare 200
(explain, locate, transform not run), greedy generation, 220 new tokens. Control = random unit directions with the same centres (same numeric targets for switching). Files `results/contextual_runs/teacher_*.json`.

| condition | detect acc | P(H) funny / plain | gap | says H | answers changed vs raw | compare | valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 0.655 | 0.92 / 0.67 | +0.25 | 0.81 | - | 0.570 | 1.000 |
| dense wall, erase | 0.560 | 0.89 / 0.84 | **+0.05** | 0.87 | 0.14 | 0.540 | 1.000 |
| random control, erase | 0.650 | 0.91 / 0.67 | +0.24 | 0.80 | 0.01 | 0.560 | 1.000 |
| dense wall, set 1% | 0.480 | 0.37 / 0.33 | +0.04 | 0.35 | 0.57 | 0.490 | 0.968 |
| random control, set 1% | 0.485 | 0.83 / 0.77 | +0.06 | 0.80 | 0.34 | 0.470 | 0.922 |
| dense wall, set 99% | 0.530 | 0.96 / 0.92 | +0.04 | 0.94 | 0.23 | 0.380 | 0.863 |
| random control, set 99% | 0.475 | 0.74 / 0.67 | +0.07 | 0.70 | 0.44 | 0.385 | 0.858 |

By template (the Step 9 held-out candidate is template 5, one per task; n detect / compare = 159 / 168 seen, 41 / 32 for template 5):

| condition | detect acc, seen | P(H) f / p, seen | says H, seen | detect acc, T5 | P(H) f / p, T5 | says H, T5 |
|---|---:|---:|---:|---:|---:|---:|
| raw | 0.660 | 0.93 / 0.68 | 0.82 | 0.634 | 0.86 / 0.63 | 0.76 |
| erase | 0.560 | 0.90 / 0.86 | 0.88 | 0.561 | 0.86 / 0.79 | 0.83 |
| set 1% | 0.459 | 0.22 / 0.17 | 0.19 | 0.561 | **1.00 / 0.95** | **0.98** |
| set 99% | 0.535 | 0.97 / 0.96 | 0.96 | 0.512 | 0.95 / 0.79 | 0.88 |

- **Zeroing works.** Gap +0.25 -> +0.05 with the random control at +0.24 and 1% of answers changed (14% for the real wall). It does not leave a neutral model: P(H | plain) rises 0.67 -> 0.84 (says "Humorous" 0.87), so the erased state reads as humorous-ish by default, accuracy -9.5 points.
  Compare moves 0.570 -> 0.540 (control 0.560). This is the first dense wall that works on the multi-task benchmark (Finding 30 stopped at the sparse L35-L5 wall: +0.25 -> +0.08).
- **Switching works only partly.** Set to 99%: says "Humorous" 0.94. Set to 1%: 0.35 (0.19 on seen templates), which misses the Step 9 threshold of 0.3, while the gap closes (+0.04) in both. **The random control is not inert at large targets here** (set 1%: 34% of answers changed, valid 0.922; set 99%: says H 0.70, 44% changed, valid 0.858), as in Finding 29 (control MCC 0.69-0.76).
  So a switching claim rests on the real-minus-control difference (says H 0.35 vs 0.80 at 1%; 0.94 vs 0.70 at 99%), not on an untouched control. Compare accuracy falls to 0.38-0.49 and validity to 0.86-0.97 at the 1% / 99% settings (a relative judgment is damaged when both texts are set to the same level).
- **Template 5 is resistant, on a small sample.** On the 41 detect items of template 5 even the teacher's 1% setting leaves says-"Humorous" at 0.98 (seen templates: 0.19) while the 99% setting reaches 0.88; erase behaves as on seen templates (gap +0.07). n = 41 / 32: a pointer, not a result. It matters for Step 9: the student's held-out comparison must be against the teacher **on the same template-5 items**, not against the seen-template average.
- Against Findings 30-31 on the same data: the per-template bank switched completely at a single layer (L15: says-"Humorous" 0.17 / 1.00), the dense per-template wall switches less cleanly at 1% (0.35); the shared bank does not switch at all (0.75-0.91). The teacher is a real, but imperfect, target.

**Step 9 teacher gate (criterion 1 of `CONTEXTUAL_ERASER.md`): passed on zeroing, partly on switching.** Zeroing meets the gap criterion (<= +0.10, control within 0.05 of raw). Switching misses the 1% threshold (0.35 > 0.3) and the control is not inert. Going on to the student is Itai's call; the student is judged against these numbers.

Not established: Luna-judged quality; explain, locate, transform and produce under the dense teacher; per-layer dose curves; held-out tasks; any claim that humor information is removed (MLP probe audit not run).

Artifacts: `contextual_teacher.py`, `run_contextual_teacher.sh`, `multitask_erase.py` (stage_fit and stage_calibrate parametrised by layers and paths), `results/contextual_runs/teacher_*.json`, `results/contextual_teacher.log`.


---

## Finding 33: the first contextual student does not reproduce the dense teacher; the failure is primarily map prediction, with unstable switching targets

Recorded 2026-12-04 (`contextual_student.py`, `contextual_student_stages.py`; phase-A state checkpoint and `results/contextual_runs/student_state_*.json`). The student trained for 3,750 batches over 22,500 teacher-fit prompts from templates 0–4; template 5 was excluded. Training loss fell from ~8.3 early to ~1.5 at the end. The student wall passed the exact identity check on 8/8 prompts. These are implementation/training checks, not evidence of teacher matching.

| detect condition | seen templates: P(H|funny) / P(H|plain), gap | T5: P(H|funny) / P(H|plain), gap | accuracy seen / T5 |
|---|---:|---:|---:|
| teacher erase | 0.898 / 0.859, +0.039 | 0.864 / 0.789, +0.074 | 0.560 / 0.561 |
| teacher random erase control | 0.920 / 0.662, +0.258 | 0.864 / 0.684, +0.179 | 0.660 / 0.610 |
| student state erase | 0.909 / 0.761, +0.149 | 0.909 / 0.789, +0.120 | 0.597 / 0.561 |
| student state random erase control (corrected) | 0.943 / 0.662, +0.281 | 0.864 / 0.737, +0.127 | 0.673 / 0.585 |

The student increases the seen-template gap relative to raw direction's random control (0.149 vs 0.281), rather than closing it. The direction-specific effect is therefore in the wrong direction on seen templates; on T5 the two gaps are nearly equal (0.120 vs 0.127). The old `student_state_control.json` was generated before a condition-name dispatch bug was noticed: it was another real erase, not the random control. It is preserved as `student_state_control_misrouted.json` and is not used above. The actual control is `student_state_random_erase.json`.

| student switching condition | detect validity seen / T5 | compare validity seen / T5 | note |
|---|---:|---:|---|
| set 1% | 0 / 0 | 0 / 0 | all 400 replies invalid JSON/schema; no behavioral switching interpretation |
| set 99% | 0.887 / 0.976 | 0.988 / 0.969 | not a successful switch; detect says-H gap seen −0.058 and T5 −0.045 |
| random control at 1% | 0.660 / 0.366 | 0.750 / 0.969 | highly disruptive; invalid outputs common |
| random control at 99% | 0.421 / 0.268 | 0.423 / 0 | strongly disruptive; invalid outputs common |

Teacher controls are also disruptive at switching targets (Finding 32), so these conditions cannot support claims from the raw real-target outcomes alone. Student set-1% has no valid outputs, unlike teacher set-1% (seen validity 0.943, T5 1.0).

**Why the first model failed (diagnostic, not a proven single cause).** On actual frozen-model states from a 48-prompt seen-template sample (6,912 eligible token-layer points), median student/teacher direction cosine is 0.289; median relative centre error is 0.868. Median absolute predicted/teacher target ratio is 0.889, but its q99 is ~4 and maximum ~20. Relative edit-energy error has median ~1.2 for erase and q99 ~63. This points to poor direction/centre recovery and a heavy-tailed target error, not simply too few optimization steps. The initialized 64-direction dictionary itself has nearest-atom mean cosine 0.53 at L35, 0.54 at L25, 0.60 at L15, 0.66 at L5 and 0.74 at L0; the trained state query's median cosine on actual token states is only 0.289. Thus there is both a possible dictionary/decoder capacity ceiling (especially at later layers) and a clear failure to select/use atoms well. More data may help, but the current 22,500 prompts already cover 30 templates; the evaluation gate fails despite a decreasing scalar training loss. The present evidence does not isolate capacity from objective/optimization/teacher-map noise. Increasing hidden width or adding more prompts without first addressing that mismatch would be an uninformative expensive run.

**Decision.** Step 9's student criterion (>=70% teacher effect on seen templates) fails for zeroing; the state student is not a distilled solution. Do not claim generalisation or information removal. Next, run one controlled capacity ablation (first increase dictionary K from 64 to 256 while holding prompts, optimizer, and query width fixed) and compare actual-state teacher/student directions and edit errors before expensive generation. If quantization improves but behavior does not, then widen the query or revise the objective; only afterward test more fit prompts. Phase B is not justified yet: the phase-A teacher map is not reproduced even on raw states. `state_pos` and the static baseline are deferred until the state student matches the teacher at least on seen-template token-level diagnostics.

Artifacts: `contextual_student_stages.py`; `diagnose_contextual_student.py` (teacher-centre probe); `diagnose_contextual_student_states.py` (actual-state sample); `results/contextual_student_state.log`, `results/contextual_student_state_eval.log`, `results/contextual_student_state_eval_corrected.log`; `results/contextual_runs/student_state_*.json`.


## Finding 34: S1 (random split) students do not reproduce the teacher; the direction target is learnable but the edit-miss metric is unusable

Recorded 2026-12-06. Full write-up, design and reproduction: `S1_RANDOM_SPLIT.md` (findings S1-F1 to S1-F8). Summary:

- Three students (m0 layer only, m1 direct head, m2 dictionary) predict a unit direction and three positions along it (erase, 1%, 99%); only `c . d` matters, so no centre vector. Train on all six templates, test on the 400 sentence-disjoint benchmark items (0 of 400 overlap).
- Test, edit miss (0 = teacher's edit, 1 = no edit) and direction cosine to the teacher: m1 0.78 / cos 0.52, m2 0.82 / cos 0.43, m0 0.96 / cos 0.23. The token state helps, the dictionary does not. Training on every token instead of a random 256 per layer and batch (the cap discarded 55%) changed the numbers only in the third decimal.
- Noise ceiling: two teachers on disjoint halves of the train data agree at direction cosine 0.67, i.e. a ceiling of about 0.88 for the full-data teacher; the gap to 0.52 is real. But their erase edit miss against each other is 1.10, so the miss cannot be the success criterion (the agreed 70% gate would sit at the noise floor). Behaviour of half-data teachers (detect gap, raw +0.251): A +0.142, B +0.100, full teacher +0.046, random control +0.242 (standard error about 0.05).
- The old trainer (Finding 33) fed prompts sorted by length, one pass, tasks in blocks: a likely contributor to its failure.
- Not measured: the behaviour of any S1 student. No claim of generalisation or information removal.


## Finding 35: the teacher's direction is high-dimensional and keyed by (task, offset); a (w, beta0) readout student does not beat the direct student; the old m1 erases about half as well as the teacher on seen templates and cannot set 1%

Recorded 2026-12-07. Full write-up, chronology and reproduction: `S1_RANDOM_SPLIT.md` sections 8 to 18; explainer page `edit_parameterization.html`. Summary:

- **Teacher structure (teacher-only arithmetic).** The direction is not low-dimensional: mean cosine of the best rank-k reconstruction, pooled over the 36 layers (one shared head), is 0.535 / 0.613 / 0.703 / 0.801 / 0.905 at
  k = 64 / 128 / 256 / 512 / 1024. Post slots (92% of slots) are set mostly by (task, offset after the item): pairwise cosine 0.66 / 0.54 / 0.44 (layers 0 to 11 / 12 to 23 / 24 to 35) across templates of one task at the same
  offset, 0.32 / 0.32 / 0.24 for adjacent offsets, 0.18 / 0.11 / 0.08 for far offsets, 0.20 / 0.12 / 0.08 across tasks. The calibration offset `b` is about 0 (median |b| 0.020 logits), so the 1% / 99% positions are
  symmetric around the erase position (two free scalars); the position `p0` varies across slots as much as the step `h = 4.595 / a`. In logit units `w = a d / 4.595` and `beta0` are O(1).
- **Re-parametrisation.** The edit is exactly `x' = x - (l(x) - l*) w / |w|^2` with `l(x) = w . x + beta0`, `l*` = -1 / 0 / +1 for 1% / 50% / 99%: one vector and one scalar (2,048 + 1 numbers); `4.595 = ln 99` is a convention.
- **A plain MLP that outputs exactly `(w, beta0)`** (two hidden layers of 1,024, `beta0` head sees the predicted `w`, 5.67M parameters, no dictionary, no per-layer base), one pass over all tokens (90 minutes), does **not**
  improve on the old direct head (m1): test direction cosine 0.527 vs 0.520, erase edit miss 0.816 vs 0.778. Judged by the teacher's readout, the student's erase leaves 0.85 of the teacher's reading
  (half-data teachers 0.33, random direction 1.00); its `beta0` error (median 0.25) is twice the typical token reading `|l_T|` (0.12). Decision: return to unit direction + three scalars.
- **Behaviour of the old m1 (every token), S1, detect n = 200 per condition.** Humor-detection gap (P(says Humorous | joke) - P(says Humorous | not a joke)): raw 0.25, teacher erase 0.05, **m1 erase 0.15**, random-direction
  control 0.28 (about 40% of the gap closed against 80% for the teacher). Set 99%: says Humorous 0.97 (teacher 1.00; the raw model already says it 81% of the time). **Set 1%: every one of the 400 replies is invalid**
  (the teacher's works: 0.81 -> 0.37); the student's random-direction control at the same offsets is only 15% invalid, so the breakage is specific to its own direction and 1% offset (cause not diagnosed). Paired accuracy
  drop versus raw: detect teacher +0.095 +- 0.051, m1 +0.045 +- 0.051, control -0.015 +- 0.022; compare accuracy under m1's erase is 0.45 (teacher 0.54): possible side effects, only suggestive.
- **Not claimed / not measured:** this is the easiest split (S1, seen phrasings); a single gap has about +-0.1 sampling uncertainty; m0 and m2 behaviour not run; the cause of the 1% failure and the effect of more epochs
  (the loss was still falling) are untested; no claim of generalisation or information removal. Direction rather than position is the main limit: with a perfect position the erase residual would still be about
  1 - cos^2 = 0.72 for cosine 0.53 (rule of thumb), against 0.85 observed.
