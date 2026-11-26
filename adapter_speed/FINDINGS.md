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

## Action items, in order

| # | Action | Cost | Status |
|---|---|---|---|
| 1 | Run a closed-form linear erasure of humor (needs no training) to learn how much is achievable with straight-line maps | minutes | **done**, Finding 6 |
| 1b | Put the closed-form eraser into the full model (it is a single straight-line map, so the existing fast adapter can run it) and compare the model's answers with the raw model on the 1,000 test sentences | about 2 minutes of model time | proposed |
| 1c | Measure how much humor a small neural network can still read from erased photographs, for every method | minutes | proposed |
| 2 | Make the search score a fresh probe's result on validation data (distance from guessing), with a limit on rebuild error | small | not started |
| 3 | Make the adversary harder to fool; reward "unsure" over "wrong" | medium | not started |
| 4 | Remove the two do-nothing settings from the search | trivial | not started |
| 5 | If a straight-line erasure is not enough: test a smaller code, several annotation numbers, or an earlier layer | larger | not started |

## Open question

Step 1 came out on the good side: a closed-form straight-line erasure leaves a fresh straight-line
probe at guessing while rebuilding better than any autoencoder, so the shape is fine and the
training game is the problem. What remains undecided is the goal. Do we need to beat only
straight-line readers, or neural-network readers too? Steps 1b and 1c are the cheapest way to find
out, and they decide whether steps 2 to 4 are still worth doing.
