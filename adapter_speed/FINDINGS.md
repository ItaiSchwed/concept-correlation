# Findings and action items: the SmolLM3 humor-erasing autoencoder

Read `RESEARCH_FLOW.md` first if you have not met this project. It explains the experiment and
the four kinds of classifier (puller, adversary, frozen probe, fresh probe). This file records
what we learned after the 40-trial settings search, and what we plan to do about it.

Findings 24 onward (strict per-position layer erasure, `sentence_end` baseline) are in `FINDINGS_STRICT_ERASURE.md`.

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

## Finding 12: more fitting data reduces, but does not close, the held-out leak

The clean float32 gate is now complete. It requires every position's fresh-probe AUC to be within 0.07 of chance. Only layer 5 passes; all other layers fail:

| Layer | Worst position | Fresh-probe AUC | Deviation from 0.5 | Pass |
|---:|---|---:|---:|---|
| 35 | body tokens | 0.582 | 0.082 | no |
| 30 | suffix 5 | 0.599 | 0.099 | no |
| 25 | suffix 12 | 0.617 | 0.117 | no |
| 20 | suffix 5 | 0.677 | 0.177 | no |
| 15 | suffix 5 | 0.670 | 0.170 | no |
| 10 | suffix 5 | 0.616 | 0.116 | no |
| 5 | suffix 5 | 0.558 | 0.058 | yes |

At layer 20, fitting the eraser on train and evaluating fresh probes on held-out sentences supports the finite-sample leakage explanation. On a 2,000-sentence subset of the fit data, the worst position is suffix 9 at AUC 0.557; on the 2,000-sentence eval split, it is suffix 5 at 0.658. The fit-set score is a two-fold grouped diagnostic, not the independent test estimate.

We then selected the covariance ridge using eval, refit on train+eval (9,000 sentences), and evaluated on the untouched test set. The chosen ridge was 1.0, but all seven layers still fail the ±0.07 gate. The worst test AUCs are L35 body-mean 0.624, L30 suffix 5 0.607, L25 suffix 10 0.649, L20 suffix 5 0.706, L15 suffix 5 0.719, L10 suffix 5 0.641, and L5 suffix 11 0.600. More fit examples help some positions and hurt others; data volume alone does not make this eraser generalize position-wise.

The v2 greedy model rerun is complete. Every reply is valid. The original raw model MCC is 0.820.

| Layer | Last-token erasure MCC | All-position erasure MCC |
|---:|---:|---:|
| 35 | -0.088 | not run |
| 30 | -0.017 | -0.066 |
| 25 | 0.088 | 0.037 |
| 20 | 0.516 | -0.025 |
| 15 | 0.809 | 0.123 |
| 10 | 0.817 | 0.656 |
| 5 | 0.817 | 0.817 |

At L20, applying the eraser to all positions changes behavior much more than editing only the final token (MCC 0.516 to -0.025). At L15, the last-token edit has essentially stopped working (MCC 0.809), while all-position erasure still partially suppresses the classifier (MCC 0.123). By L10, even the all-position edit is only partial (MCC 0.656 versus 0.817 last-token-only); by L5 it has no measurable effect (0.817 either way). This supports your interpretation that an edit limited to the final position is more readily bypassed or reconstructed from other prompt positions, while distributing the edit preserves more of the behavioral effect at L15 and L20. It does **not** establish that untouched positions are the mechanism: all-position editing changes more of the prompt and can also have broader effects. The switch test and matched controls still matter.

The completed model results are in `results/erase_clean_model.json` with `v2_` keys. These behavioral numbers do not show an overall improvement from refitting: at L35 the last-token MCC is -0.088, and deeper layers remain sensitive to which positions are edited. The generation-free set-value test is complete; see Finding 15 and `results/switch_test.json`.

## Finding 13: a sparse wall of linear erasers blocks signal recovery

I composed the existing per-layer all-position erasers into sparse walls, with one hook per layer and no new erasure rule. A one-layer L30 wall reproduces the existing all-position adapter exactly on all 24 smoke-test prompts.

| Condition | MCC | Valid replies | Says Humorous |
|---|---:|---:|---:|
| Raw | 0.820 | 100% | 32.5% |
| Single L10 all-position | 0.656 | 100% | 34.5% |
| Single L5 all-position | 0.817 | 100% | 33.1% |
| Wall L10–35, all-position | **-0.145** | 100% | 40.2% |
| Matched-control wall L10–35 | 0.879 | 100% | 31.7% |
| Wall L5–35, all-position | **-0.026** | 100% | 38.0% |
| Matched-control wall L5–35 | 0.883 | 100% | 31.5% |

The real walls remove the humor-label association almost to chance while preserving valid replies; matched controls preserve the original classifier. L10–35 is stronger than either single-layer anchor. Adding L5 to the wall does not materially improve the result, consistent with L5 alone doing nothing; the leverage comes from the intermediate/late layers. This supports blocking later recovery by repeating edits across layers, not merely by piling on arbitrary damage. Probe-level nonlinear leftovers are the next check. Results: `results/wall_model.json`, `results/wall_responses.json`; code: `wall_eraser.py`.

## Finding 14: both walls suppress behavior, but an MLP still reads humor

The L10–35 wall lowers generation MCC from 0.820 to -0.145 while its matched control retains 0.879; the L5–35 wall gets -0.026 with its control at 0.883 (Finding 13). The corrected probe captures the final physical prompt-token state under left padding, matching generation; an earlier `mask.sum()-1` extraction was wrong and its results are discarded.

| State at L10 | Ridge linear AUC / MCC | Standardized, clipped MLP AUC / MCC |
|---|---:|---:|
| Raw | 0.907 / 0.732 | 0.936 / 0.775 |
| After L10–35 wall | 0.650 / 0.267 | 0.999 / 0.971 |
| After L5–35 wall | 0.500 / 0.104 | 0.999 / 0.979 |

Across five random seeds × three L2 strengths (15 MLP fits per condition), mean AUC (SD) was raw **0.99899 (0.00015)**, L10–35 **0.99856 (0.00044)**, and L5–35 **0.99921 (0.00020)**. Mean MCC was 0.982, 0.980, and 0.978 respectively (SD ≤0.005). The MLP result is therefore stable across these settings: both walls leave the label readily decodable by a nonlinear probe. Ridge is much weaker after the wall, especially L5–35. This is a probe on one representation/layer and one test split; it does not establish that every layer or every nonlinear decoder behaves identically.

The all-position walls suppress the model’s one-word behavior, but they do **not** remove every decodable humor signal from the L10 state. Ridge readout approaches chance, while the MLP recovers the label almost perfectly on held-out edited states. Behavior and representation diverge: the wall blocks the model’s measured response without eliminating information an external nonlinear classifier can use.

The captured features are finite and moderate (absolute maximum about 1.9; standardized test 99th percentile about 2.7). sklearn emitted internal overflow warnings during fitting, so I replicated the MLP across five seeds and three L2 strengths: 15 fits per condition. Across both walls, MLP AUC stayed 0.998–0.999; mean MCC was 0.977–0.982 with SD 0.002–0.005. The replication is stable across these settings, but still one held-out split and one probe architecture—not a universal nonlinear-capacity bound. Results are in `results/wall_probe_stable.json` and `results/wall_probe_replicates.json`; earlier wrong-index `wall_probe.json` values are invalid.

## Finding 15: at L20 the template suffix is sufficient; at L15 the erasure is distributed

I ablated the position groups on the 1,000-sentence test set using the generation-free Humorous-minus-Not readout.

| Layer | All positions | Full 12-token template suffix only | Sentence-body-only | Last 1 template token | Last 3 | Last 5 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | -0.024 | -0.014 | 0.817 | 0.518 | 0.507 | 0.046 |
| 15 | 0.126 | 0.285 | 0.782 | 0.809 | 0.804 | 0.791 |

At L20, erasing only the 12-token shared template suffix is essentially as effective as the full all-position edit. Editing the sentence body alone does nothing, and the final five template tokens are sufficient to bring MCC close to chance. The final one or three tokens leave substantial behavior. This supports the claim that the answer relies on a short template suffix at L20.

At L15, neither the body nor the last five template tokens alone erase the association; template-only is only partial. The earlier all-position MCC 0.123 indicates the effect is distributed across positions at this layer, rather than localized to the final suffix. Results are in `results/position_ablation.json`, code in `position_ablation.py`.

## Finding 16: which prompt positions carry the answer depends on depth

We ran six position masks at L20 and L15: the full all-position edit, the complete shared template suffix only, sentence-body positions only, and the last 1, 3, or 5 template tokens only. All scores use the same generation-free Humorous-minus-Not readout on the 1,000 held-out test sentences.

| Layer | Full edit | Template suffix only | Body only | Last 1 | Last 3 | Last 5 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | -0.024 | -0.014 | 0.817 | 0.518 | 0.507 | 0.046 |
| 15 | 0.126 | 0.285 | 0.782 | 0.809 | 0.804 | 0.791 |

At L20, editing template positions alone is sufficient to erase the answer association, while editing sentence-body positions alone has essentially no effect. The final five template tokens nearly suffice; the final one or three do not. At L15, the pattern is distributed: template-only helps, but is not enough, and editing only the final five template tokens or body tokens leaves most of the behavior intact. The full all-position mask is required for the strongest suppression. These results localize where the answer depends on prompt state; they do not prove the model stores humor exclusively in those positions. Results are in `results/position_ablation.json`.

## Finding 17: setting the erased coordinate moves the answer, but rarely switches the concept selectively

The generation-free readout matches the model's generated first word on all 1,000 test sentences, validating its use as a fast behavioral measure. Raw MCC from the readout is 0.820, matching the greedy generation result.

| Layer | Erase MCC | Force plain MCC | Force funny MCC | Random-write plain MCC | Random-write funny MCC | Midpoint dose MCC |
|---:|---:|---:|---:|---:|---:|---:|
| 35 | -0.09 | -0.09 | 0.09 | 0.65 | 0.63 | -0.00 |
| 30 | -0.02 | -0.11 | -0.06 | 0.81 | 0.83 | 0.12 |
| 25 | 0.09 | -0.11 | -0.12 | 0.82 | 0.83 | 0.19 |
| 20 | 0.52 | 0.31 | 0.34 | 0.82 | 0.83 | 0.56 |

At L30, L25 and L20, setting the real coordinate to its funny or plain mean changes the answer much more than a matched random write. The dose sweep is not uniformly a clean classifier-preserving switch. At L35, moving from dose -1 to +2 takes P(Humorous) from 0/0 to 1/1 for funny/plain inputs; the model mostly emits the same answer for both classes. The midpoint dose is more selective at L30 (P(Humorous|funny)=0.49 vs P(Humorous|plain)=0.36, MCC 0.12) and L25 (0.64 vs 0.44, MCC 0.19), but these are modest effects. L20 is stronger: the midpoint gives 0.80 vs 0.20 (MCC 0.56), and force-funny gives 0.93 vs 0.58 (MCC 0.34), while erasure retains MCC 0.52. The fitted coordinate levels at L20 are anti-aligned with labels (funny mean 0.174, plain mean 0.649), so this is not the simple "funny is a larger coordinate" story; the intervention still changes behavior selectively.

All-position interventions at L20 and L15 erase more reliably than they write selectively. At L20, all-position erasure gives MCC -0.025, force-plain -0.110 and force-funny 0.011; the midpoint dose gives P(Humorous)=0.52 on funny and 0.46 on plain (MCC 0.060). At L15, all-position erasure has MCC 0.123, force-plain 0.07, and force-funny -0.04. The matched random writes at both layers retain MCC 0.82–0.83. So the direction-specific edits alter the output beyond a same-form random write, but forcing the full set of positions mostly creates a class-independent response. The tested switch is a real behavioral control, not yet a selective semantic toggle.

The random-write control is unexpectedly strong at L30/L25: it largely preserves raw classification (MCC 0.81–0.83), as intended for a nuisance direction. At L35 it degrades more (0.63–0.65), so the control is not uniformly benign. Overall, the edit is position- and layer-dependent: the real direction changes the answer beyond a similar-sized random write at these layers, but forcing a class-average coordinate often causes broad answer bias rather than selectively converting plain inputs into humorous ones while preserving funny inputs. The full dose and all-position analyses are complete; see `results/switch_test_v2.log` and `results/switch_test.json`.

## Finding 18: longer-generation pilot stays fluent, but needs blind judging

I ran five tasks on ten balanced test prompts (five funny, five plain), with raw, L10–35 wall off at prompt/every step, matched-control wall at prompt/every step, and L20 force-funny at prompt/every step. All outputs were nonempty and there were no obvious gibberish failures in the inspected examples. Continue/Explain/Create hit the 64-token cap in nearly every condition; Rewrite averaged 56–64 tokens, Control 48–57.

The first examples preserve the source topic under the wall. Differences across conditions are subtle to the eye, not a dramatic disappearance of humor. The matched-control every-step output sometimes begins with an unrequested "Not Humorous" (for example in Explain), which is a warning that repeated edits can alter answer style even when the matched-control classifier score looked healthy. The simple uniqueness statistic showed no exact duplicate outputs, but it is not a fluency or humor score.

This pilot cannot support a quality claim: 10 prompts per task, selected from the original train/test domain, no blind judge, and no human ratings. The next step is to review these outputs, improve task phrasing (the current Create prompts leak the joke into the seed sentence), and set up the planned blind judge for fluency, content preservation and humor. Artifacts are `results/generation_pilot_v2.json` and `results/generation_pilot_v2_responses.json`; code is `generation_pilot.py`.

## Finding 19: the generation pilot is valid but the blind judge finds little humor

A blind `gpt-6-luna` judge scored all 350 outputs (5 tasks × 10 prompts × 7 conditions) on humor, fluency and preservation, using 0–4 scales. Every score is finite and within range, but this judge has **not** been calibrated against Itai's ratings, so these are directional only.

| Task | Raw humor | Wall off, every step | Matched control, every step | L20 set-funny, every step |
|---|---:|---:|---:|---:|
| Continue | 0.0 | 0.0 | 0.0 | 0.0 |
| Rewrite | 0.3 | 0.2 | 0.3 | 0.4 |
| Explain | 0.0 | 0.0 | 0.0 | 0.0 |
| Create | 0.1 | 0.0 | 0.0 | 0.0 |
| Control | 0.1 | 0.1 | 0.0 | 0.1 |

The nearly-zero humor scores suggest the pilot prompts and selected source sentences did not elicit much humor in the generated continuations, including raw. This is a poor test of suppression/on-switching rather than evidence that the wall removed humor. Mean fluency was mostly 1.8–2.7/4 and preservation 1.9–3.0/4; outputs were nonempty, but several hit the 64-token cap and the judge flagged some truncation or irrelevant detail. The raw and edited examples looked broadly similar by eye.

Important implementation caveat: the set-funny condition uses the L20 last-token direction; the wall-off condition uses the L10–35 all-position wall. The pilot also seeds Create with the humor-labeled source sentence, so it is not a clean "switch humor on from neutral" test. Before full-scale judging, calibrate 30 items against human labels, rewrite prompts so Create starts from a neutral seed, use a longer cap where needed, and make the judge rubric distinguish humor in the output from humor in its source. Artifacts: `results/generation_pilot_v2.json`, `results/generation_pilot_v2_responses.json`, and `results/generation_judge_v2.json`.

### GPT-Luna annotation of the 30-item generation calibration sheet

Per Itai's instruction, GPT-Luna annotated all 30 blind items on humor, fluency and preservation (0–4); ratings and rationales are in `results/generation_calibration_30_luna.json`. The hidden condition key was not used during annotation. This replaces the need for human annotation for this project decision, but it is **model-only annotation**, not human ground truth or independent calibration.

As a consistency check, I matched these 30 items to their entries in the existing 350-output GPT-Luna judge run. Exact score agreement was 93% for humor (MAE 0.10), 77% for fluency (MAE 0.30), and 50% for preservation (MAE 0.50). This measures within-model consistency only; the shared annotator means it cannot validate the rubric independently.

Across the 30 items, mean humor was 0.13/4, fluency 2.07/4 and preservation 2.67/4. In the raw condition (10 items), humor was 0.00/4 in every task; wall-off-every-step averaged 0.20/4 and set-funny-every-step 0.20/4. With only two items per task-condition cell, treat those condition summaries as descriptive, not inferential. The current pilot is therefore a poor test of humor suppression or induction; redesign prompts to elicit humor reliably before scaling.

## Finding 21: chat-formatted generation prompts improve output quality, but intervention effects remain weak

The first v3 prompt attempt was invalid: prompts were passed as plain text rather than through SmolLM3's chat template, so the model continued prompt instructions and generated meta-commentary. I corrected the formatting, used `/no_think`, curated five funny and five plain source sentences, gave Create ten neutral topics, required one sentence, and scored the resulting v3c pilot blindly with GPT-Luna. The run has 150 ratings (five tasks × ten prompts × three conditions); every output was nonempty and none reached the 48-token cap. The judge returned valid 0–4 scores for every item.

| Task | Raw humor | Wall off, every step | L20 set-funny, every step | Raw fluency |
|---|---:|---:|---:|---:|
| Continue | 1.8 | 0.9 | 1.3 | 4.0 |
| Rewrite | 1.3 | 1.3 | 1.5 | 3.9 |
| Explain | 0.4 | 0.3 | 0.4 | 3.9 |
| Create | 1.8 | 1.8 | 1.4 | 3.9 |
| Control | 0.0 | 0.0 | 0.0 | 4.0 |

All-task means are humor 1.06/4 raw, 0.86 wall-off, and 0.92 set-funny; fluency is 3.94, 3.74, and 3.94 respectively. This is not a clean intervention success: wall-off lowers Continue humor by 0.9 points but leaves Rewrite and Create unchanged, and set-funny produces no consistent gain. With only ten prompts per task, these are descriptive pilot results, not an inferential estimate.

A key prompt effect is that raw Continue ratings on funny-source and plain-source subsets are similar (2.0 vs 1.6; n=5 each), despite their different labels. The explicit request to make outputs funny appears to dominate source-label differences, so these prompts test humor generation under intervention more than preservation/suppression of humor already present in the prompt. Create starts from neutral topic seeds, avoiding the earlier label leakage, but its score also shows no intervention separation. Do not scale this prompt set unchanged. Improve the stimulus contrast and run a larger pilot before the full 100-prompts-per-task evaluation.

Artifacts: `generation_pilot_v3.py`, `results/generation_pilot_v3c.json`, `results/generation_pilot_v3c_responses.json`, `generation_judge_v3.py`, and `results/generation_judge_v3c.json`. Ratings are GPT-Luna model annotations, not human ground truth. The malformed v3b run used prompts without the chat template and is diagnostic only; do not pool it with v3c.

## Finding 22: humor instructions drive output humor more than the tested interventions (paired prompt-mode pilot)

The v3c pilot suggested that task instructions could overwhelm input humor labels and intervention effects. I first ran a paired 10-per-label diagnostic, then expanded to 30 humorous and 30 neutral source items for Continue and Rewrite, plus 30 neutral topic seeds for Create. The same sources were used under humorous versus neutral instructions, crossed with raw, L10–35 wall-off-every-step and L20 last-token set-funny-every-step. The completed v2 run has **900 outputs**, all blindly rated by GPT-Luna with prompt mode and condition hidden. These are model-only annotations, not human ground truth.

| Task | Humorous instruction: raw / wall / set-funny | Neutral instruction: raw / wall / set-funny |
|---|---|---|
| Continue | 1.43 / 1.23 / 1.28 | 0.28 / 0.18 / 0.35 |
| Rewrite | 1.30 / 1.10 / 1.50 | 0.73 / 0.65 / 0.78 |
| Create | 1.93 / 1.87 / 1.67 | 0.00 / 0.00 / 0.00 |
| **Task-balanced mean** | **1.56 / 1.40 / 1.48** | **0.34 / 0.28 / 0.38** |

The paired source-level prompt-mode effect under raw decoding is **+1.22 humor points** (95% bootstrap CI 1.08–1.35), task-balanced across the three tasks. Under humorous instructions, wall-off changes humor by **−0.16** (−0.28 to −0.04); set-funny changes it by **−0.07** (−0.19 to +0.06). The interaction of wall-off with prompt mode is −0.09 (−0.23 to +0.04); the set-funny interaction is −0.11 (−0.25 to +0.03). Thus the wall has a small average decrement under humorous instructions, but there is no evidence that the effect reliably differs by prompt mode, and set-funny does not produce a positive lift. Fluency remains high: 3.89/4 for humorous prompts and 3.97/4 for neutral prompts in raw; all 900 responses were nonempty.

For Continue/Rewrite, each task uses the same 60 held-out sentences (30 funny, 30 plain), paired across tasks and prompt modes, and filtered using a predefined list of sensitive group/violence terms. Raw humorous-instruction ratings only weakly distinguish funny from plain source labels: Continue 1.60 vs 1.27; Rewrite 1.50 vs 1.10. Under neutral instructions the pattern is inconsistent (Continue 0.50 vs 0.07; Rewrite 1.43 vs 0.03), reinforcing that this is a generated-output prompt test, not a clean measure of inherited source humor. Create uses 30 ordinary neutral topics. Treat the result as evidence that the explicit instruction strongly controls generation and that tested edits have only small effects in this setup—not proof of no effect or a calibrated human-quality judgment.

Artifacts: `generation_prompt_mode_pilot.py`, `generation_prompt_mode_judge.py`, `analyze_generation_prompt_mode.py`, `results/generation_prompt_mode_pilot_v2.json`, `results/generation_prompt_mode_responses_v2.json`, `results/generation_prompt_mode_judge_v2.json`, `results/generation_prompt_mode_analysis_v2.json`. The earlier 180-output run is a separate preliminary sample; do not pool it with v2.

## Finding 23: recipe revisions improve structure but have not removed lexical shortcuts

The original balanced-data audit flagged source/genre, topic, headline syntax, register, question-answer templates, spelling, punctuation, formatting and vocabulary as likely label cues. Three small Luna-generated pilots show that high same-model label agreement and clean mechanics are not enough.

| Pilot | Scenarios | Reviewed/retained | Mechanical/duplicate result | Scenario-grouped simple AUC | Scenario-grouped BoW AUC |
|---|---:|---:|---|---:|---:|
| v2 | 104 | 624 / 617 | All 624 normalized sentences are unique; length constraints pass | 0.723 | 0.834 |
| v3 | 20 | 120 / 112 | Mechanical checks pass; 7 normalized hard-negative duplicates across sibling scenarios | 0.677 | 0.765 |
| v4 | 20 | 120 / 118 | One scenario per generation call; preflight passes with 120 unique sentences | 0.633 | 0.815 |

GPT-Luna marked 7/624 v2 items as label disagreements (6 H_news, 1 P_news), 1/113 v3 items (H_news), and 2/120 v4 items (both H_news). Those agreement rates are model-only and not independent validation. The v3 lexical content overlap check for the matched humor/plain pairs was better (median content-word Jaccard 0.548 conversational, 0.538 news), yet BoW remained high; v4 removed the v3 hard-negative duplicates but still had BoW AUC 0.815. The recurring issue is that changing joke framing changes lexical content, while generated humor topics or scenarios can correlate with the label even when register, duplicate rate and lengths are controlled.

**Decision:** none of these pilots are accepted as training data. Do not start full generation. Next recipe revision should separate fact-ledger creation from humor/plain realization: sample the entities, event and proposition ledger first, then generate two contrastive phrasings that preserve the same facts, independently verify proposition preservation, and construct scenario-specific hard negatives with no reused template. Keep the scenario-level split and reject or redesign if BoW/simple baselines remain strong. Even a lower same-model BoW score is only a screening result, not human-validated evidence.

Artifacts: `data/RECIPE.md`, `data/preflight.py`, `data/gen/pilot_v2_*`, `data/gen/pilot_v3_*`, `data/gen/pilot_v4_*`, and `results/data_audit.md`.

The first pilot generated 36 scenarios (216 sentences). Blind Opus review marked 9 unsure and agreed with the intended label on the other 207 (95.8% retained); there were no observed disagreements among retained items. This is a model audit, not human ground truth. A scenario-grouped five-fold audit on those 207 retained sentences gives AUC 0.797 for simple surface features and 0.862 for bag-of-words. See `data/gen/pilot_validation_stats.json` and `data/gen/pilot_audit.json`.

### Follow-up pilot v2: model agreement is high, but shortcuts remain

GPT-Luna generated 104 scenarios (624 sentences: 208 humorous/plain minimal-pair examples and 208 hard negatives) across 13 domains. All six sentence types are complete and 8–30 words; all pairs are within the 25% length constraint; no humorous sentence contains the forbidden humor words. Blind GPT-Luna review returned a definite label for all 624: 617 agreed with the intended label, seven disagreed, and none were marked unsure. All six humorous news-register items and one plain news item were flagged; conversational pairs and both hard-negative types had no disagreements. The review file includes per-item labels, rationales, and keep/drop decisions. Because the same model generated and reviewed these examples, the 98.9% agreement is **not independent label validation**.

The scenario-grouped five-fold audit on the 617 retained sentences gives **AUC 0.730 for simple surface features and 0.843 for bag-of-words** (median characters: H_conv 97, P_conv 91, H_news 92, P_news 88, N_humor_topic 96, N_quirky 95). The cue-only baseline has improved relative to the previous 36-scenario pilot (0.797 simple, 0.862 BoW), but the BoW result remains far above chance. High Luna agreement did not solve topic/register/lexical shortcuts. Do not use pilot v2 as training data or claim OOD humor control. Revise the recipe to make plain and humorous news items more separable only by humor, audit topic overlap and lexical cues explicitly, then rerun the grouped audit before scaling.

Artifacts: `data/gen/pilot_v2_*.json`, `data/gen/pilot_v3_*`, `data/gen/pilot_v4_*`, their review-decision/validated/stat/audit files, and `results/data_audit.md`. All reviewer scores remain GPT-Luna model annotations, not human ground truth.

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
