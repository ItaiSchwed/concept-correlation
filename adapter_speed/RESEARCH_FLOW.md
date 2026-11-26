# How the concept-erasure experiment unfolded

The story of the humor-erasure work on SmolLM3-3B, in the order it happened: the original idea, what
the layer-level and model-level tests looked like, why a 40-trial hyperparameter search turned out to
be fooling us, how a closed-form linear eraser changed the picture, and what the full-model sweep
says. Numbers are test-split numbers unless stated. `FINDINGS.md` has the itemized findings and the
action list; this file is the narrative.

## The idea

The starting point was a notebook result on Qwen3-1.7B: a *linear* autoencoder over a single layer's
last-token hidden state, trained so that one latent coordinate (the annotation slot) carries a binary
concept and the remaining 2,047 coordinates (`z_main`) do not. If it works, you get a concept switch:
encode, pin the annotation coordinate to a value, decode. Pin it to 0 and the concept should be gone;
pin it to a high or low percentile of its training range and you should force the concept on or off.

We ported it to SmolLM3-3B (36 layers, d=2048), picked from six candidate models because it was the
strongest zero-shot humor classifier we could run locally (first-word MCC around 0.81). The concept is
a binary humor label: 10,000 sentences, 31.9% jokes, split 7,000/2,000/1,000 for train, validation, test.

## The object being manipulated

Each sentence is wrapped in a chat prompt asking for one word, "Humorous" or "Not". We take the
residual stream at the output of the last decoder block (layer 35, before the final norm) at the last
prompt token, which is the position that emits the answer. That gives `X ∈ R^{n×2048}` and `y ∈ {0,1}^n`.

Two facts about this position matter for everything later:

- The answer is read from it through the final RMSNorm and the LM head. The first generated token
  ("Hum…" versus "Not") is decided by `r · RMSNorm(x)`, which is linear in `x` up to a per-vector scalar.
- Humor is the dominant axis of variation here. The first principal component of `X` carries 47% to 63%
  of the variance at layers 35, 30 and 25 and separates the classes with AUC 0.97 to 0.98 on its own.

## Chapter 1: layer-level work (the model is not running)

Everything at this level happens on the cached `(X, y)` table.

**The reference probe.** A logistic probe on raw `X` gets MCC about 0.98. The model's own generated
answers score MCC 0.76, so the state encodes the concept much more cleanly than the model verbalizes it.

**The autoencoder.** Linear encoder and decoder, 2048 to 2048, last latent coordinate is the annotation.
The loss is `MSE(x̂, x) − λ1·BCE(adv(z_main), y) + λ2·BCE(z_ann, y)`: reconstruction, minus the adversary's
loss (the encoder tries to fool it), plus a puller term that treats the annotation coordinate as a logit
for the label. The adversary is a linear head on `z_main`, updated once per batch on detached codes. Its
hyperparameters were first copied from the Qwen run.

**The interventions.** After training, three edits of the annotation coordinate: set to 0 (neutral), set
to the train 99th percentile (positive), set to the train 1st percentile (negative). Because the encoder
and decoder are linear and one coordinate is pinned, each edit collapses to a single affine map
`x' = A x + b` (that is what `fold_ae` computes and what the fast adapter runs).

**How we scored it.** The trainer trains a probe once on original states for 8 epochs and applies it,
frozen, to the reconstructed, neutral, positive and negative states. The adversary's MCC on `z_main` is
the second signal. A good run has a high reconstruction score, near-zero adversary MCC and near-zero neutral MCC.

The reproduced Qwen recipe on SmolLM3 gave: reconstruction MSE 0.022, puller MCC 0.93, adversary MCC 0.76,
neutral MCC 0.49. So the concept was clearly in the annotation slot, but it was also still in `z_main` and
survived the neutral edit.

## Chapter 2: model-level work (the model is running)

Here the affine map goes inside the model. A forward hook on layer 35 replaces the last prompt token's
vector with `A x + b` while the model processes each of the 1,000 test prompts. The model then generates
greedily for up to 12 tokens, and we parse the first word. The hook can fire only during the prompt
pass (prefill-only) or at every generated token (all-steps).

Because a broken model can look like a model that forgot the concept, the harness reports the valid-reply
rate and counts invalid replies as "Not". It also has a control that injects Gaussian noise matched to the
edit's size.

First result: the AE hook in prefill-only mode changed nothing (F1 0.832 against raw 0.827, paired
bootstrap CI for the difference −0.026 to +0.037). All-steps mode was destructive: 59.7% valid replies,
every reply hitting the 12-token cap, because decode-time states are out of the distribution the AE
was trained on. That matches the layer-level picture: the neutral state still carried the concept.

## Chapter 3: the hyperparameter search that looked great

The Qwen settings were a poor guess for a different model, so we ran Optuna: 40 trials of
multivariate TPE over `lr`, `adversarial_lr`, `λ1`, `λ2` and the adversary step ratio. Selection was
validation-only. The objective was roughly `−(0.65·|neutral MCC| + 0.35·|adversary MCC|)` with
guardrails on reconstruction, puller strength and MSE, applied both across trials and for picking each
trial's best epoch. The top three configurations were repeated over three seeds and the winner
(trial 26) was retrained once and tested.

On its own scoreboard it won decisively: adversary MCC fell from 0.76 to 0.20, and the neutral MCC from
the trainer's probe went to exactly 0.0, with F1 also exactly 0.0.

## Chapter 4: why we stopped believing it

An F1 of exactly 0 together with an MCC of exactly 0 is a constant predictor. A probe trained on original
states, applied to states the AE has shifted, can collapse to "always Not" without anything having been
removed. A separately trained post-hoc probe on the same winner gave neutral MCC 0.62, worse than the
baseline's 0.49, so the two neutral measurements already disagreed.

We rebuilt the check so the probe cannot be fooled by distribution shift: refit a fresh logistic probe
on the transformed *train* states and score it on the transformed test states, five seeds per arm.

| Quantity (test, mean of 5 seeds) | Qwen settings | Optuna winner |
|---|---|---|
| Fresh linear probe on neutral states, MCC | 0.978 | 0.979 |
| Fresh linear probe on `z_main`, MCC | 0.979 | 0.978 |
| MSE of the neutral state from the original | 0.041 | 0.081 |

The search had optimized two metrics that a weak adversary and a frozen probe can both be fooled on. A
fresh probe reads the concept just as well as from the raw states (0.976). Reading the trainer explains
how this happens: the adversary is linear and gets one update per batch, so it lags a moving target; the
encoder maximizes its cross-entropy, which is cheapest to do by flipping the signal rather than erasing it
(the frozen probe's AUC on neutral states came out below 0.5); the best epoch is picked by the very
adversary being fooled; and the search drove `λ1` to the bottom of its range. We also found that the two
"ratio" hyperparameters repeat an identical gradient on the same batch, so they do nothing (ratios 1, 3
and 5 gave runs within noise of each other).

## Chapter 5: the closed-form detour

The AE is linear, so a neutral edit is an affine map. That reframes the whole thing: instead of asking
whether training can find a good affine eraser, ask what the best one is. For a binary label and the goal
"no linear readout correlates with the label", the answer is known in closed form (the LEACE result).

With `μ, Σ` the mean and covariance of the train states and `c = Cov(x, y)` (which is proportional to the
difference of class means):

- Whiten with `Σ^{-1/2}`, and let `u = Σ^{-1/2} c / ‖Σ^{-1/2} c‖`. This is the whitened direction along
  which the label and the state co-vary.
- Project that direction out in the whitened space and map back:
  `x' = x − Σ^{1/2} u uᵀ Σ^{-1/2} (x − μ)`.

An equivalent way to see it, which is the easiest to hold in your head: let `a = wᵀ(x − μ)` with
`w ∝ Σ^{-1} c`. This is the OLS prediction of the label from the state, scaled to unit variance. Then
`x' = x − Cov(x, a)·(a − ā) / Var(a)`. In words: regress the best linear predictor of the label out of the
state. Afterwards `Cov(x', y) = 0` exactly on the fit data, so no linear readout is correlated with the label.
We verified numerically on our layer-35 data that the two forms agree to about 1e-6 of the state scale.

Folded into the form we already use, `A = I − s wᵀ` with `s = Σ^{1/2}u` and `b = s·(wᵀμ)`. So `A − I` has rank
one, and the adapter that ran the autoencoder runs this eraser unchanged. Practically, 2,048 dimensions from
7,000 samples makes `Σ` noisy, so we add a ridge of 0.01 times the mean variance. A sweep from 1e-6 to 1
made no difference to the fresh-probe result.

A fairness note: orthogonally projecting out the class-mean difference also zeroes the cross-covariance, and
a fresh linear probe is at chance after either. What LEACE buys is a smaller change: at layer 35 the relative
damage is 0.369 against 0.452 for the orthogonal projection, and 0.496 against 0.613 at layer 25.

Layer-level result for the closed-form eraser, with fresh probes on the erased states:

| Probe on the erased states | Test result |
|---|---|
| Linear (logistic) | MCC 0.000, AUC 0.47 to 0.51 |
| Small MLP (128 hidden units) | MCC 0.97 to 0.98, AUC 0.995 or better |
| MSE of the erased state from the original | 0.023 to 0.025 |

Two takeaways. The architecture was never the limit: an affine map reaches chance for linear readers with
less damage than any AE we trained, so the training recipe was what failed. And only linear information is
gone; an MLP still reads the concept at every layer we tried.

## Chapter 6: the model-level sweep

Linear erasure should matter exactly where the readout is linear, which is the last layer. So we ran the
closed-form eraser inside the model at layers 35, 33, 30, 25, 20, 15, 10 and 5, each time fit on that
layer's train states, applied at the last prompt token only (prefill-only), in fp32 so bf16 rounding does
not blur the erasure. Each layer got three conditions: the real eraser, a shuffled-label eraser, and a
damage-matched control.

The shuffled-label control turned out to be too weak: it removes 0.1% of the state variance against 31%
to 50% for the real eraser. The damage-matched control fixes that by removing the largest principal
components that do not predict humor until the same variance is gone. It matched within 1% at layers 35 and
20 (26 and 13 components) and only reached 30% to 32% of the 43% to 49% target at layers 33, 30 and 25, where we
stopped at 400 components.

| Erase at layer | Valid replies | Says "Humorous" | MCC, humor erased | MCC, damage-matched control |
|---|---|---|---|---|
| none (raw model) | 99.6% | 33% | 0.757 | not applicable |
| 35 | 100.0% | 28% | 0.06 | 0.81 |
| 33 | 99.6% | 28% | 0.05 | 0.74 |
| 30 | 99.5% | 28% | 0.12 | 0.74 |
| 25 | 99.7% | 30% | 0.14 | 0.77 |
| 20 | 99.0% | 33% | 0.38 | 0.80 |
| 15, 10, 5 | 99.6% | 33% to 34% | 0.73 to 0.74 | not run |

At layers 35 to 25 the model's answer decouples from the label while staying valid and keeping a plausible
class mix, and removing the same amount of unrelated variance does not do it. Erasing at every decode step
at layer 35 also works (99.6% valid, MCC 0.02), unlike the AE, which produced garbled output.

## What the story leaves open

- **Why the effect fades with depth.** At layer 15 and below, a fresh linear probe is at chance after erasing,
  yet the model answers as before. Either the model rebuilds the signal by attending to the untouched
  sentence tokens (we edit only the last position), or the nonlinear remainder that the MLP probe finds is
  being used. The sweep cannot tell these apart; erasing at all prompt positions would.
- **Soft spots in the result.** Erased replies are wordier (77.5% exactly one word at layer 35, against 84.6% for
  raw), some contradict themselves after the first word, and every number is a single greedy run with an MCC
  standard error of about 0.03 on 1,000 sentences.
- **What the concept is.** The negatives are mostly news and encyclopedia sentences, and a TF-IDF classifier
  already gets AUC 0.98 and MCC 0.83. Humor is separable even at layer 5 (AUC 0.999). The results are about
  joke versus news until we test with harder negatives.
- **What the AE was for.** The autoencoder's real selling point was the switch, forcing the concept on or off,
  not just erasing it. Whether the closed-form direction supports that (setting the annotation to the class
  means and checking that the answer follows) is untested.
- **Weak overlap with the output head.** The removed direction has cosine only 0.10 with the head's
  "Humorous minus Not" direction (about 0.02 is chance in 2,048 dimensions), so this is not simply logit editing.

## Where things are

- Photographs of the state, the original AE and its layer-level evaluation: `train_smollm3.py`
- The 40-trial search and the fresh-probe check of it: `search_smollm3_ae.py`, `eval_ae_isolation.py`
- The closed-form eraser: `leace_baseline.py`
- The layer sweep, controls and model-level harness: `erase_sweep.py`
- Running an affine map inside the model: `fast_adapter.py`
- Itemized findings and next steps: `FINDINGS.md`
