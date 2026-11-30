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
