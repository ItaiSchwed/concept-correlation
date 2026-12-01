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
