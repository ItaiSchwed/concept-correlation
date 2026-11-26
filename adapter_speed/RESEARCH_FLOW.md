# The humor-erasure experiment: the story so far

We wanted to find where a language model keeps its "this sentence is a joke" knowledge, and remove
it. This is how that went, in order, including the part where our best result turned out to be an
illusion. `FINDINGS.md` has the itemized list of findings and next steps.

## The goal and the setup

The model is SmolLM3-3B. We show it a sentence and ask for one word: "Humorous" or "Not". We have
10,000 labeled sentences (about a third are jokes, the rest are mostly news and Wikipedia lines),
split 7,000 train, 2,000 validation, 1,000 test.

The thing we edit is the hidden state at layer 35, the last layer, at the last token of the prompt.
That is the exact spot where the model's answer comes out: after it, there is only a normalization
and the output head. So if humor is "in the model's decision", this vector is where to look.

Saving that vector for every sentence gives a table: one row of 2,048 numbers per sentence, plus the
label. This lets us work in two modes:

- **Layer-level:** study the saved table on its own. The model is not running.
- **Model-level:** put an edit back into the running model and see what it actually answers.

## Act 1: the original idea, tested on the saved table

The starting point was a result on a different model (Qwen): a small autoencoder that squeezes the
vector into a code and rebuilds it. It is trained so that one slot of the code holds "how funny", and
the other 2,047 slots do not. Then you can set that one slot to zero, decode, and get the same vector
with the humor taken out.

Two helper classifiers shape the training. One reads only the humor slot and is rewarded for finding
humor there. The other (the adversary) reads only the remaining slots, and the autoencoder is rewarded
for fooling it.

To check it, we trained a probe on the original vectors and ran it on the edited ones. A probe on the
untouched vectors scores MCC about 0.98, so the humor is clearly there and easy to read. With the
settings copied from the Qwen run, the edited vectors still scored 0.49. Humor survived the edit.

## Act 2: plugging it into the real model

We hooked the edit into layer 35 so the model sees the modified vector while answering the 1,000 test
sentences. We read the first word of each reply. Along with MCC we track the share of valid replies,
because a model can look like it "forgot humor" when we have simply broken it into babble.

Result: no change in the answers (F1 0.832 against 0.827 for the unedited model). Applying the edit at
every generated token instead made things worse: only 60% of replies were valid. So the edit wasn't
removing the humor, and layer-level and model-level agreed on that.

## Act 3: tuning it, and the trap

The Qwen settings were a guess for a new model, so we ran an Optuna search with 40 trials. It scored
each setting by how well the adversary and the probe were fooled. The winner looked like a breakthrough:
the adversary's score dropped from 0.76 to 0.20, and the probe's score on edited vectors went to exactly
zero.

Exactly zero, with an F1 of exactly zero too, meant the probe had simply started answering "not funny" for
everything. A probe trained on original vectors can collapse like that when its inputs shift, even if
nothing was removed. So we ran a stricter check: train a **fresh probe on the edited training vectors**,
which gets a fair chance to find whatever humor is left.

| Fresh probe on the edited vectors (MCC, mean of 5 runs) | Original settings | Search winner |
|---|---|---|
| Humor still readable | 0.978 | 0.979 |

Nothing had been removed. The search had optimized scores that a weak adversary and a probe frozen on
the originals can be fooled on, not the thing we cared about. While reading the training code we also
found that two of the search's settings did nothing at all. The winner also reconstructed vectors about
twice as badly as the original recipe.

## Act 4: the linear solution that worked

The autoencoder is linear, so its "set the humor slot to zero" edit is, at the end, just one matrix
multiply plus an offset. That suggested a different question. Instead of asking whether training can find
a good edit of that form, is there a way to just compute the best one?

For removing linear information about a binary label there is: a closed-form method called LEACE. The
recipe is short.

1. **Make one funniness number per sentence.** Fit a linear regression that predicts the label from the
   2,048 numbers. Its output is one number per sentence. On our data it separates jokes from non-jokes
   almost perfectly (AUC 0.999). It plays the same role as the autoencoder's humor slot, but it is
   computed directly.
2. **Measure how much each of the 2,048 numbers moves with it.** That is a fixed list of 2,048 slopes.
3. **Subtract it.** From each vector, take away the part explained by the funniness number.

Nothing left in the edited vector correlates with the funniness number, and since that number is the best
linear predictor of the label, no linear reader can recover the label from it. Everything is fitted on
train vectors only, and test vectors go through the same fixed edit.

A toy example makes it concrete. Four sentences, two numbers each:

| Sentence | Vector | Label |
|---|---|---|
| A | (4, 3) | joke |
| B | (6, 5) | joke |
| C | (2, 3) | not |
| D | (4, 5) | not |

The humor is hidden in the difference x1 − x2, which is +1 for both jokes and −1 for both non-jokes.
The funniness number comes out as +0.5 for A and B and −0.5 for C and D, and the slopes are (2, 0).
Subtracting gives A = (3, 3), B = (5, 5), C = (3, 3), D = (5, 5). A joke and a non-joke are now the
same point.

On our real data this erases linear information completely: a fresh linear probe on the edited test
vectors is at chance (AUC about 0.5), and the edit changes the vectors by about 13% of their length.
It also damages the vectors less than any autoencoder we trained, with no training at all. So the
autoencoder's architecture was never the problem. Our training recipe was.

Two limits to keep in mind. It only removes what a linear reader can find: a small neural net can still
read humor from the edited vectors at every layer we tried. And it matters because of where we edit.
At layer 35 only a rescale and a matrix multiply follow, which are linear, so an eraser of linear
information should be enough to affect the answer.

## Act 5: testing it in the real model, layer by layer

We ran the same edit inside the model at layers 35, 33, 30, 25, 20, 15, 10 and 5 (each fitted on that
layer's own training vectors). For each layer we also ran a control that removes just as much of the
vector's variance, but from directions unrelated to humor. That is how we tell "the humor is gone"
from "we broke the model".

| Edit at layer | Valid replies | MCC, humor erased | MCC, same-size unrelated edit |
|---|---|---|---|
| no edit | 99.6% | 0.76 | not applicable |
| 35 | 100% | **0.06** | 0.81 |
| 30 | 99.5% | **0.12** | 0.74 |
| 25 | 99.7% | **0.14** | 0.77 |
| 20 | 99% | 0.38 | 0.80 |
| 15, 10, 5 | 99.6% | 0.73 | not run |

From layer 35 down to 25 the model's answers stop following the humor of the sentence, replies stay
valid, and it still says "Humorous" about 28% to 30% of the time. The same-size unrelated edit does not
do this, so it is the humor, not the damage. Applying the edit at every generated token also works at
layer 35, unlike the autoencoder. At layer 20 the effect is partial, and at layer 15 and below the model
answers as well as before.

**Could the signal be leaking back in through the other tokens?** So far we edited only the last prompt
token, and later layers can attend to the untouched sentence tokens. To check, we repeated the whole sweep
editing every prompt position that depends on the sentence (the last token keeps its own edit; the others get
an edit fitted on pooled per-token states, where one funniness number explains about 69% of the label variance).

| Edit at layer | MCC, last token only | MCC, all positions | MCC, same-size unrelated edit, all positions |
|---|---|---|---|
| 35 | 0.06 | 0.04 | not run (nothing can change at the last layer) |
| 30 | 0.12 | 0.05 | 0.77 |
| 25 | 0.14 | 0.11 | 0.76 |
| 20 | 0.38 | 0.37 | 0.80 |
| 15 | 0.73 | 0.66 | not run |
| 10 | 0.74 | 0.65 | not run |
| 5 | 0.73 | 0.73 | not run |

It barely changes anything. The model still recovers at layer 15 and earlier even when the linear humor
signal is gone from every sentence token, so "it re-reads the unedited tokens" is not the explanation. One
caution: generation on this machine is not deterministic (two runs of the raw model disagree on the first
word for about 13% of sentences), so each MCC here is only good to about 0.05, and differences smaller than
that, such as 0.12 vs 0.05 at layer 30, shouldn't be read as real.

## Where we are

- At the last layers, we can make the model's answer independent of the humor with a closed-form edit and
  no training.
- It stops working at earlier layers, and re-reading the unedited tokens is not why: erasing at every prompt
  position barely changes the picture. Either later layers recompute humor from what is left (a small neural
  net can still find it everywhere), or some humor is specific to individual tokens and our pooled edit
  misses it.
- The data is easy. A bag-of-words classifier already gets MCC 0.83, so this is closer to "joke vs news"
  than to humor in general.
- Erased replies are a bit wordier, and every number is a single run on a noisy setup (see above).
- We haven't tested the other half of the autoencoder's promise: forcing the model to say "Humorous" or
  "Not" by setting the humor number instead of removing it.

## Where the code is

- Saving the vectors, the autoencoder and its layer-level tests: `train_smollm3.py`
- The 40-trial search and the fresh-probe check of it: `search_smollm3_ae.py`, `eval_ae_isolation.py`
- The closed-form edit: `leace_baseline.py`
- The layer-by-layer test in the model, with controls: `erase_sweep.py`; the all-positions version:
  `erase_all_positions.py`
- Running an edit inside the model: `fast_adapter.py`
- Full list of findings and next steps: `FINDINGS.md`
