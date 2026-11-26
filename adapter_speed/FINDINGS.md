# Findings and action items: the SmolLM3 humor-erasing autoencoder

Read `RESEARCH_FLOW.md` first if you have not met this project. It explains the experiment and
the four kinds of classifier (puller, adversary, frozen probe, fresh probe). This file records
what we learned after the 40-trial settings search, and what we plan to do about it.

## Finding 1: the search "won" on its own scores but erased nothing

The search picked settings that made the adversary and the frozen probe fail. A fresh probe,
trained on the erased data, reads humor just as well as before. Test split, mean of 5 runs:

| What we measured | Original settings | Search winner |
|---|---|---|
| Adversary MCC while training (lower = more erased) | 0.76 | 0.20 |
| Frozen probe MCC on erased photographs | 0.49 | 0.00 |
| Fresh probe MCC on erased photographs | 0.978 | 0.979 |
| Fresh probe MCC on the 2,047 non-annotation numbers | 0.979 | 0.978 |
| Rebuild error (lower is better) | 0.026 | 0.067 (varies a lot between runs) |

A probe on the untouched original photographs scores 0.976, so a score near 0.98 means the humor
is fully still there. The numbers behind this table are in `results/ae_isolation_comparison.json`.

**Action:** treat "fresh probe on erased data" as the only trustworthy erasure score. Never again
use the adversary or the frozen probe as the thing a search optimizes.

## Finding 2: a frozen probe can say "erased" when nothing was erased

The winner's frozen probe scored MCC 0.0 and F1 0.0 on the test set, which means it answered
"not funny" for every sentence. That is a classifier confused by shifted inputs, not evidence of
erasure. In our 5-run check its ranking of funny versus not funny was even *reversed* (AUC 0.1 to
0.4, where 0.5 is guessing), which suggests the signal was flipped, not removed. Treat the
reversal as a hint: we have not tested it directly.

**Action:** report the frozen probe only as a side note. If we want to confirm the flipping story,
check the sign of the winner's annotation values against the labels.

## Finding 3: the adversary is easy to beat

In `trainers/ae_trainer.py` the encoder, decoder and adversary are all single straight-line maps.
After every batch the adversary gets exactly one small update, while the encoder is rewarded for
maximizing the adversary's loss. Three consequences:

- The encoder only has to beat the adversary as it is right now. Re-encoding humor in a different
  direction does that, and a freshly trained classifier simply finds the new direction.
- Maximizing a classifier's loss is most cheaply done by making it confidently *wrong* (flipping
  the signal), which hides nothing.
- The best epoch of each run is picked by the adversary's score, which favors moments when it
  happened to be confused. Even one config varied from 0.39 to 0.77 adversary MCC across seeds.

**Action:** make the adversary a harder opponent (fully re-fit it every N steps, or use a
closed-form one) and reward the encoder for making it *unsure* (a coin flip) instead of wrong.

## Finding 4: two search settings do nothing

`training_ratio` and `adversarial_training_ratio` repeat the same gradient on the same batch, so
the update is identical whatever their value. We trained the same setup with the adversary ratio 1
and 5 and the encoder ratio 3 (one seed each); the runs differed only within normal noise:

| Run | Adversary MCC | Rebuild error | Puller MCC |
|---|---|---|---|
| adversary ratio 1 | 0.798 | 0.0256 | 0.940 |
| adversary ratio 5 | 0.748 | 0.0243 | 0.940 |
| encoder ratio 3 | 0.745 | 0.0249 | 0.940 |

The search spent one of its five dimensions on a dial that does nothing, and the winner's
`adversarial_training_ratio = 3` carries no meaning.

**Action:** remove both from the search space, or change the trainer so they really give the
adversary more steps (a fresh forward and update each time).

## Finding 5: the search chose settings with a weak adversary pull

The top trials all had `lambda1` (the strength of the tug-of-war) around 0.13 to 0.16, near the
bottom of the allowed range, and a large adversary learning rate. The search got its low score by
weakening the contest, not by winning it.

**Action:** after fixing the score (Finding 1), rerun the search with a wider and better-shaped
range, including more weight on the adversary.

## Finding 6: a closed-form eraser beats every trained autoencoder (action item 1, done)

With no training at all, we can compute the one direction in the 2,048 numbers that carries humor
for a straight-line classifier, and subtract it (this is called LEACE; code in `leace_baseline.py`,
raw numbers in `results/leace_baseline.json`). Test split, fresh probes trained on the erased data.
The "rebuild error" here is the distance between the erased and the original photograph, which is
the fair comparison with the autoencoders' erased photographs:

| Method | Straight-line fresh probe, MCC | Small neural-net fresh probe, MCC | Rebuild error of erased photograph |
|---|---|---|---|
| Nothing erased (original photograph) | 0.976 | not measured | 0 |
| Autoencoder, original settings (5 runs) | 0.978 | not measured | 0.041 |
| Autoencoder, search winner (5 runs) | 0.979 | not measured | 0.081 |
| **Closed-form eraser** (any of 6 smoothing strengths) | **0.000** (AUC 0.47 to 0.51) | **0.97 to 0.98** | **0.023 to 0.025** |

Two things follow:

- **The autoencoder's shape is not the problem.** A straight-line map can erase everything a
  straight-line classifier can read, and with *less* damage than any autoencoder we trained. The
  number removed alone is a near-perfect humor detector (AUC 1.0). Our training recipe, not the
  architecture, is what failed.
- **A small neural network still finds humor in the erased photographs** (MCC about 0.98). That is
  expected: a straight-line eraser only promises to beat straight-line classifiers. So "erased"
  currently means "erased for straight-line readers". Whether that is enough depends on how the model
  itself reads this layer. We are inserting at its last layer, so the model reads the answer
  through (nearly) a straight-line step, but we have not tested it.

The tests printed numerical-overflow warnings from the numerical library, as the earlier run did.
The results look sane (the probe on raw photographs scores 0.976 and the removed number alone
scores AUC 1.0), but we have not chased down the warnings.

**Action:** use the closed-form eraser as the target to beat and as a ready-made adapter for the
full-model test (see below).

## Finding 7: inside the full model, the closed-form eraser removes the answer's link to humor, and the model keeps replying sensibly (action items 1b and 1d, done)

We put the closed-form eraser inside SmolLM3 at the last word of the prompt and let the model answer
the 1,000 test sentences. "The model stopped being able to tell" could also mean "we broke the model and
it now answers at random", so every row shows how often the reply was valid ("Humorous" or "Not" at the
start), how often it said "Humorous", and two controls:

- **Shuffled-label control:** the same kind of eraser, fit on shuffled labels, so it removes a direction
  unrelated to humor. It is tiny: 0.1% of the state's variance, against 31% to 50% for the real eraser.
  It only shows that a small harmless edit changes nothing.
- **Damage-matched control:** remove the biggest components of the state that do *not* predict humor,
  until as much variance is gone as the real eraser removes. At layers 35 and 20 this matched within 1%
  (26 and 13 components). At layers 33, 30 and 25 it reached only 30% to 32% of the 43% to 49% target
  before we stopped at 400 components, so there it is a partial match.

The raw model, with nothing changed, gives 99.6% valid replies, says "Humorous" 33% of the time and
scores MCC 0.757. In the table, MCC counts an invalid reply as "Not".

| Erase at layer | Valid replies, humor erased | Says "Humorous" | MCC, humor erased | MCC, shuffled-label control | MCC, damage-matched control |
|---|---|---|---|---|---|
| 35 (last) | 100.0% | 28% | **0.06** | 0.79 | 0.81 |
| 33 | 99.6% | 28% | **0.05** | 0.75 | 0.74 |
| 30 | 99.5% | 28% | **0.12** | 0.74 | 0.74 |
| 25 | 99.7% | 30% | **0.14** | 0.73 | 0.77 |
| 20 | 99.0% | 33% | 0.38 | 0.70 | 0.80 |
| 15 | 99.6% | 34% | 0.73 | 0.75 | not run |
| 10 | 99.6% | 34% | 0.74 | 0.75 | not run |
| 5 | 99.6% | 33% | 0.73 | 0.73 | not run |

What this shows:

- **From layer 35 down to 25 the answer stops following the humor of the sentence** (MCC from 0.76 to
  0.05 to 0.14), while 99.5% or more of replies stay valid and the model still says "Humorous" for about
  28% to 30% of sentences. Both controls leave the model at MCC 0.70 to 0.81. So it is not nonsense output
  and not simply "we removed a lot" (a tight match at layers 35 and 20, a partial one at 33 to 25).
- **Higher up is easier.** At layer 20 only part of the effect remains (MCC 0.38), and at layer 15 and
  below the model answers exactly as well as before.
- **Erasing at every generation step at layer 35 also works** (99.6% valid, MCC 0.02). The trained
  autoencoder's all-steps version had produced long garbled text instead.

Two soft spots:

- **The replies get wordier.** Only 77.5% of replies are exactly one word after erasing at layer 35,
  against 84.6% for the raw model. The rest add text, such as "Not. This sentence is not humorous..."
  or "Humorous. Wait, no, that's not right". We read only the first word, so a reply that contradicts
  itself later still counts as valid.
- **One run each, and the decoding was sampling.** One shuffle, one fit, and the generations used temperature 0.6
  (Finding 10), so any single MCC is only good to about 0.05 and differences of 0.07 or less, such as those among
  layers 35 to 25, are not evidence.

## Finding 8: humor is the biggest single direction in the model's state, and this dataset makes it easy

- At layers 35, 30 and 25 the largest direction of variation across sentences carries 47% to 63% of
  all the variance, and that one direction alone separates humor from non-humor with AUC 0.97 to 0.98.
  That is why the real eraser removes 37% of the variance at layer 35: it is mostly removing this one
  direction. To a large degree the state is the humor decision.
- Even at layer 5 a straight-line classifier scores AUC 0.999. The "not funny" sentences are mostly news
  headlines and encyclopedia sentences, and the "funny" ones are jokes. A plain bag-of-words classifier
  gets AUC 0.98 and MCC 0.83. So this data tests "joke versus news" more than humor in any deep sense,
  and our results are about that.

**Action:** add harder not-funny sentences (short, witty or odd but not jokes, and jokes that read like
plain statements) before drawing any conclusion about humor in general. See item 8.

## Finding 9: erasing at every prompt position barely helped, but that edit was incomplete, so it tells us little (action items 6 and 6b)

A fresh linear probe is at chance after erasing at every layer, yet the model's answer recovers at layers 15
and below. One suspect was that the model re-reads the sentence: we had edited only the last prompt token,
and later layers can attend to the untouched sentence tokens. So we also erased at every prompt position that
can depend on the sentence (about 29 tokens per sentence, everything after the shared system prompt). The last
token kept its own eraser, and every other position got one eraser fit on pooled per-token states (200,288 token
vectors from the train sentences, the sentence's label used for every token).

| Edit at layer | Valid, last token | MCC humor erased, last token | MCC same-size unrelated edit, last token | Valid, all positions | MCC humor erased, all positions | MCC same-size unrelated edit, all positions |
|---|---|---|---|---|---|---|
| no edit | 99.6% | 0.76 | not applicable | same | same | not applicable |
| 35 | 100.0% | 0.06 | 0.81 | 99.6% | 0.04 | not run |
| 33 | 99.6% | 0.05 | 0.74 | 99.4% | 0.03 | not run |
| 30 | 99.5% | 0.12 | 0.74 | 99.5% | 0.05 | 0.77 |
| 25 | 99.7% | 0.14 | 0.77 | 99.6% | 0.11 | 0.76 |
| 20 | 99.0% | 0.38 | 0.80 | 99.5% | 0.37 | 0.80 |
| 15 | 99.6% | 0.73 | not run | 99.4% | 0.66 | not run |
| 10 | 99.6% | 0.74 | not run | 99.6% | 0.65 | not run |
| 5 | 99.6% | 0.73 | not run | 99.9% | 0.73 | not run |

Editing every position changed little. That looked like evidence against re-reading, but two follow-up checks
(each is a fresh probe, no generation) show the all-positions edit was not complete.

**Check 1: is the linear erasure complete at every position?** We applied the same all-positions edit to saved
states at the edited layer and fit a fresh linear probe per kind of position (AUC on test sentences, 0.5 = chance).
"Tail" is the five template tokens after the sentence and before the last token, "body" is sentence tokens (six
sampled per sentence), "body mean" is the mean over a sentence's body tokens.

| Edit layer | Last token, before / after | Tail tokens, before / after | Body tokens, before / after | Body mean, before / after |
|---|---|---|---|---|
| 30 | 0.999 / 0.537 | 0.998 / **0.998** | 0.969 / 0.735 | 0.999 / 0.949 |
| 20 | 0.999 / 0.478 | 0.998 / **0.998** | 0.978 / 0.792 | 0.999 / 0.985 |
| 15 | 0.999 / 0.513 | 0.997 / **0.997** | 0.980 / 0.769 | 0.999 / 0.975 |
| 10 | 0.998 / 0.564 | 0.998 / **0.998** | 0.973 / 0.685 | 0.999 / 0.921 |

The last token is erased, but **the tail tokens are untouched** (the pooled eraser is dominated by the many
sentence tokens and misses the direction humor takes in the template tokens) and the body is only partly erased.
The tail tokens sit right next to the position that answers, so they are the likeliest to be re-read.

**Check 2: where does humor come back?** We ran the model with the all-positions edit at layer L, captured the
last token's state at later layers, and fit a fresh linear probe on each (AUC, no edit gives 0.999 at every layer).

| Edit at layer | Probe at the edited layer | One layer later | Two layers later | Layer 35 |
|---|---|---|---|---|
| 30 | 0.781 | 0.994 | 0.996 | 0.999 |
| 20 | 0.634 | 0.997 | 0.998 | 0.996 |
| 15 | 0.687 | 0.999 | 0.999 | 0.998 |
| 10 | 0.619 | 0.996 | 0.998 | 0.999 |

What the two checks say:

- **Linear humor is readable again one layer after every edit.** That fits the last token re-reading the
  unerased tail tokens, but we have not tested that.
- **Readable is not the same as used.** At an edit at layer 30 the probe reads humor at 0.99+ in layers 31 to 35,
  yet the model's answer stays erased (MCC 0.05 to 0.12). So a probe recovering cannot by itself explain why
  answers recover at layers 15 and below.
- **At the edited layer the last token is not fully erased inside the model** (probe AUC 0.62 to 0.78, against 0.48
  to 0.56 offline for the same edit). See Finding 11.

**Our earlier conclusion that re-reading the other tokens is not the explanation is withdrawn.** That run did not
erase the tail tokens, and the edited last token was not fully erased either. Why the effect fades with depth is
an open question again.

One more detail: the direction the eraser removes matches the output head's own "Humorous versus Not"
direction only weakly (cosine 0.10; for two random directions in 2,048 numbers it would be about 0.02).
It is not a copy of the head. A small cosine can still matter because the amount removed is large.

## Finding 10: every model-level generation so far was sampled, not greedy

SmolLM3 ships a `generation_config.json` with `do_sample: true`, `temperature: 0.6`, `top_p: 0.95`. In our
`transformers` version (4.57.1) those silently override a user config whose values merely equal the global
defaults, so our `do_sample=False` calls still sampled. Evidence on 100 test sentences:

| Same model run twice | First word identical | Whole reply identical |
|---|---|---|
| Our "greedy" config | 82% to 86% | 68% to 70% |
| Greedy forced on the model's own config | **100%** | **100%** |

This also held in float32 (86%), so it is not numerical noise. The earlier statement that generation on this
machine is "not deterministic" was wrong: it was sampling.

What this changes:

- **Large effects stand.** The drop from MCC 0.76 to about 0.05 at the top layers and the recovery at layer 15 and
  below are far larger than sampling noise. Every smaller difference (for example 0.12 against 0.05 at layer 30)
  is not evidence.
- **Reported numbers carry sampling noise**: the AE model-level test, the layer sweep, both controls and the
  all-positions table. The "flip rate against raw" floor of about 13% is sampling.
- **The model-selection ranking needs a rerun**: the other candidate models may also ship sampling configs.
- **Fixed in code**: `force_greedy(model)` in `common.py`, used by `erase_sweep.py`, `train_smollm3.py` and
  `eval_humor.py`.

**Action:** rerun the model-level numbers with true greedy decoding (item 10).

## Finding 11: the linear erasure is fragile to tiny shifts in the states

The eraser removes a signal that is huge (a probe on the original states scores AUC 0.999), so being off by about
2% in the removal still leaves a readable remainder. We fit the erasers on states extracted with right padding
and applied them inside the model with left padding, in bf16:

- Left-padded states differ from right-padded ones by **1.5% of their norm** in bf16, and by 0.0004% in float32.
- Applying the eraser offline to left-padded bf16 states leaves a probe AUC of 0.59 to 0.78 at layers 30, 20 and 15,
  against 0.48 to 0.54 on right-padded states.
- Rounding the edited vector back to bf16 also leaks a little at some layers (layer 15: 0.51 before rounding, 0.63
  after).

So the in-model edit is only partly an erasure at the edited layer, and every model-level result so far inherits
that. In float32 the mismatch vanishes.

**Action:** run the model in float32, and fit the erasers on states from the same forward path (item 10).

## Action items, in order

| # | Action | Cost | Status |
|---|---|---|---|
| 1 | Run a closed-form linear erasure of humor (needs no training) to learn how much is achievable with straight-line maps | minutes | **done**, Finding 6 |
| 1b | Put the closed-form eraser into the full model and compare the model's answers with the raw model | done | **done**, Finding 7 |
| 1c | Measure how much humor a small neural network can still read from erased states | done for the closed-form eraser (AUC 0.996 or more at every layer); not done for the trained autoencoders | partly done, Finding 9 |
| 1d | Layer sweep with the full-model test and two controls | done | **done**, Finding 7 |
| 2 | Make the search score a fresh probe's result on validation data (distance from guessing), with a limit on rebuild error | small | not started |
| 3 | Make the adversary harder to fool; reward "unsure" over "wrong" | medium | not started |
| 4 | Remove the two do-nothing settings from the search | trivial | not started |
| 5 | If a straight-line erasure is not enough: test a smaller code, several annotation numbers, or an earlier layer | larger | not started |
| 6 | At layers 20, 15 and 10, erase humor at every prompt position, not just the last | medium | done, but the edit was incomplete (Finding 9), so inconclusive |
| 6b | Probe each position after the pooled erasure, and see where humor returns after the edit | done | **done**, Findings 9 and 11 |
| 10 | Redo the model-level numbers cleanly: true greedy decoding (Finding 10), float32 model and erasers fit in float32 on the same forward path (Finding 11), and separate erasers for the last token, each of the five tail positions and the sentence tokens, with a check that a fresh probe is at chance at every position before running the model. Cover layers 30, 25, 20, 15 and 10, last token only and all positions | about 1 to 1.5 hours | proposed |
| 11 | Rerun the AE model-level test and the six-model selection with true greedy decoding | about 1 hour | proposed |
| 7 | Test the other direction: set the annotation number to the "funny" or the "not funny" average instead of erasing it, and see whether the model's answer follows. This shows the direction really controls the answer, which is what the autoencoder was meant to do | small | proposed |
| 8 | Add hard not-funny sentences and jokes that read like plain statements, and rerun the sweep | medium | proposed |
| 9 | Compare any trained autoencoder with this closed-form eraser at the model level, not just with probes. The bar to beat at layer 35 is MCC about 0.06 with 100% valid replies, while the model still says "Humorous" about 28% of the time | small | proposed |

## Open question

The first goal, "the model's answer no longer carries humor", is already met at the last layers by a
closed form with no training, and the trained autoencoders did worse on both erasure and damage. What
is open is how deep it can go, whether the humor direction really controls the answer (items 6 and 7),
and whether this holds on harder data (item 8). Items 2 to 5, fixing the search and the adversary,
matter only if we want a trained, switchable autoencoder to beat the closed form.
