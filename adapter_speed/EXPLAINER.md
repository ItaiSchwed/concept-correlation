# The whole experiment from scratch

This is written for someone who has never seen the project. It follows one sentence from raw text
all the way to the model's final answer, and says at each step what is applied to what.

## 1. The question in one paragraph

A language model can tell whether a sentence is a joke. That ability has to live somewhere in the
model's internal numbers. Can we find where, and *subtract it*, so the model can no longer tell?
If yes, we have located and controlled the concept instead of just noticing that the model knows it.

## 2. What the model does with a sentence

We use SmolLM3-3B. We give it this prompt: an instruction ("Is the following sentence humorous?
Answer with one word: Humorous or Not"), then the sentence, and then it must start answering.

Inside, the model is a stack of 36 identical-shaped blocks, called layers (numbered 0 to 35). The
prompt is cut into small pieces called tokens. For every token, each layer holds a list of **2,048
numbers**, which is the model's current "thought" about that token. Each layer reads the lists
from the layer below, mixes in information from the other tokens, and writes an updated list.

The answer is decided at the **last token of the prompt**, the spot where the model is about to
speak. After the last layer (layer 35), two simple steps turn that token's 2,048 numbers into the
first word of the reply: a rescaling, and then one big matrix multiplication (the "output head")
that gives a score to every possible next word. The word with the top score is printed. So the
2,048 numbers of the last token at layer 35 are where the decision is finally written down.

## 3. The data

10,000 sentences, each labeled by a person: joke (about 32%) or not a joke. The "not" sentences are
mostly news headlines and encyclopedia sentences. We split them into 7,000 for building things
("train"), 2,000 for choosing settings ("validation"), and 1,000 for the final exam ("test").

## 4. Step A: take a "photograph" of the model's thought for every sentence

We run the model on each prompt, without letting it answer, and copy the 2,048 numbers of the last
token at one chosen layer. The result is a table: one row per sentence, 2,048 numbers per row, plus
the person's label. We call each row a **photograph**. Everything called **layer-level** from here on
works on this table alone. The model is not running at all.

## 5. Layer-level: what can we do with the table?

### 5.1 Reading the humor: the probe

A **probe** is a small classifier (a straight-line one, logistic regression) that looks at a
photograph and guesses "joke or not". Trained on the 7,000 train rows and tried on the 1,000 test
rows, it scores MCC 0.98. MCC is a score where 1 is perfect and 0 is guessing. So the humor is in
these 2,048 numbers, and a straight line is enough to read it. (The model's own typed answers score
only 0.76, so the probe reads the model's state better than the model reports it.)

### 5.2 The original idea: a trained autoencoder

An autoencoder squeezes a photograph into a code and rebuilds the photograph from the code. We
trained it so that one number of the code (the **annotation slot**) holds "how funny" and the other
2,047 numbers hold everything else. Then we set the annotation slot to zero, rebuild, and get a
**neutral photograph**: the original with its humor wiped. Two helper classifiers shape training:
the *puller* (reads only the annotation slot, rewarded for finding humor there) and the *adversary*
(reads only the other 2,047 numbers; the encoder is rewarded for fooling it).

### 5.3 Checking the erasing: two kinds of probes

- **Frozen probe:** trained once on the original photographs, then pointed at the neutral ones.
  It can be confused by the shift and answer "not funny" for everything. That looks like success but isn't.
- **Fresh probe:** trained anew on the neutral photographs. This is the honest test: can *any*
  straight-line reader still find humor, given a fair chance?

The trained autoencoder, and the 40-trial search that tuned it, failed the fresh-probe test: it
scored 0.98, the same as no erasing at all. Details are in `FINDINGS.md`.

## 6. The linear solution, slowly

Here is the recipe that worked, with no training. It has three steps, and then a toy example with
real numbers.

**Step 1. Make one "funniness number" per photograph.**
Fit a linear regression that predicts the label (1 = joke, 0 = not) from the 2,048 numbers. Its
prediction is a single number per sentence. Call it `a`. On our data, `a` alone separates jokes from
non-jokes almost perfectly (AUC 0.999, where 1 is perfect and 0.5 is guessing). This is exactly the
thing the autoencoder's annotation slot was trying to learn, computed directly.

**Step 2. Measure how much each of the 2,048 numbers moves along with `a`.**
For every coordinate, find the slope: when `a` goes up by one, how much does this coordinate
usually go up? Together the 2,048 slopes form one fixed list called `s`.

**Step 3. Subtract it.**
For each photograph x, compute the erased one: `x' = x - s * (a - average of a)`.
In words: *take away from the photograph the part of it that is explained by the funniness number.*

What you get: nothing left in x' correlates with `a`. And because `a` is the best straight-line
predictor of the label, no straight-line reader can use x' to predict the label. All the steps use
only the 7,000 train photographs. The test photographs are then erased with the same fixed `s` and the same
way of computing `a`.

(In the code this is written with a "whitening" formula called LEACE, which is how one proves the
result is the smallest possible change that does the job. I checked on our data that the formula and
the three steps above give the same answer, to six decimal places. The code adds a pinch of smoothing
because estimating a 2,048-by-2,048 table of spreads from 7,000 sentences is shaky.)

### A toy example you can do by hand

Four sentences, two numbers each, so we can see every step.

| Sentence | Photograph (x1, x2) | Label |
|---|---|---|
| A | (4, 3) | joke |
| B | (6, 5) | joke |
| C | (2, 3) | not |
| D | (4, 5) | not |

The humor is hidden in the *difference* x1 - x2: it is +1 for both jokes and -1 for both non-jokes.
Neither number alone gives it away.

- Step 1: the regression gives `a = 0.5*(x1-4) - 0.5*(x2-4)`, so `a` = +0.5 for A and B, and -0.5 for C and D.
- Step 2: the slopes are `s = (2, 0)`: when `a` rises by one, x1 rises by 2 and x2 does not move.
- Step 3: subtract `s * a`. A becomes (3, 3), B becomes (5, 5), C becomes (3, 3), D becomes (5, 5).

After erasing, joke A and non-joke C are the same photograph, and so are B and D. Nothing can tell
them apart now.

A tempting shortcut fails: "find the direction the probe uses, (1, -1), and delete that direction".
That gives A = (3.5, 3.5) and C = (2.5, 2.5), B = (5.5, 5.5) and D = (4.5, 4.5). Jokes are still one
step higher than non-jokes, so a straight line still separates them. This is why the recipe subtracts
the part *explained by* `a` instead of deleting the direction the probe happens to use.

### What it is as a single operation

Written out, `x' = A x + b`, where `A` is the identity matrix minus a single "rank-one" piece. We
verified that `A - I` has rank 1: the whole erasing changes each photograph in exactly one direction,
by an amount that depends on `a`. At layer 35 this changes a photograph by about 13% of its length on
average. In the model this is one matrix multiplication per prompt.

The trained autoencoder's "set the annotation to zero" step is also a single `A x + b`. So the two methods
produce the same kind of object. The autoencoder finds `A` and `b` by training. The recipe computes them in
closed form in seconds, and it gets a better answer.

### What it does not promise

It only erases what a *straight line* can read. A small neural network can still read humor from the
erased photographs (score 0.98 at every layer we tried). That matters only if something nonlinear reads
the state afterwards. At the last layer, only the rescale and the output head follow, which are
straight-line, so for the answer's first word it is enough.

## 7. Model-level: put the eraser inside the running model

Now the model runs for real, on the 1,000 test sentences. For each sentence:

1. Build the prompt and run the model through layers 0, 1, 2, ... up to the chosen layer L.
2. A hook (a small piece of code attached to layer L) takes the last prompt token's 2,048 numbers
   and replaces them with `A x + b`. Nothing else is changed: the other tokens keep their numbers.
3. The remaining layers and the output head run as usual, and the model writes its reply (up to 12
   tokens, always taking the top word).
4. We read the first word of the reply: "Humorous" or "Not". Anything else is called invalid.

The hook can act only on the prompt ("prefill only", the default) or also on every token the model writes
afterwards ("all steps").

We then compare the replies with the people's labels, and report:

- **Valid replies:** the share that starts with Humorous or Not. This catches a model that "forgot
  humor" only because we broke it into babble.
- **Says Humorous:** the share of replies saying Humorous. A broken model might say Not for everything.
- **MCC** against the labels, counting an invalid reply as Not.

### Controls: is it the humor, or just damage?

- **Raw model:** nothing changed. Valid 99.6%, says Humorous 33%, MCC 0.757.
- **Shuffled-label eraser:** the same recipe fit on scrambled labels. It removes a direction unrelated
  to humor, but a tiny one.
- **Damage-matched control:** remove the biggest parts of the state that do *not* predict humor, until as much
  of the state's spread is removed as the real eraser removes. This asks: does removing that much of
  anything break the model?

### The layer sweep

We repeat all of it at layers 35, 33, 30, 25, 20, 15, 10 and 5. A lower layer is earlier in the
model: fewer steps of processing, and more layers still to come after the edit.

## 8. What we found

| Erase at layer | Valid replies | Says "Humorous" | MCC (raw model: 0.757) | MCC with damage-matched control |
|---|---|---|---|---|
| 35 | 100% | 28% | 0.06 | 0.81 |
| 30 | 99.5% | 28% | 0.12 | 0.74 |
| 25 | 99.7% | 30% | 0.14 | 0.77 |
| 20 | 99% | 33% | 0.38 | 0.80 |
| 15, 10, 5 | 99.6% | 34% | 0.73 | not run |

- At the last layers the model's answer stops following the humor of the sentence, while its replies
  stay valid and mixed. So the humor is really removed from what the model uses to answer, not just
  broken. The damage-matched control matched tightly at layers 35 and 20 and only partly at 33, 30 and 25.
- At layer 20 only part of the effect is left, and at layer 15 and earlier the model recovers fully.
  We do not yet know whether that is because the model looks back at the untouched sentence tokens, or
  because of the nonlinear leftovers. That is the next thing to test.
- The data is easy (jokes against news), so we should not claim anything about humor in general yet.

## 9. The map: what is applied on what

```
sentences + labels
      |  run SmolLM3 up to layer L, copy the last token's 2,048 numbers
      v
the table of photographs (7,000 train rows, 1,000 test rows)
      |-- probe .................. can a straight line read humor?  (layer-level)
      |-- autoencoder ............ learn an eraser by training      (layer-level, failed)
      |-- the recipe (section 6) . compute an eraser from train rows  (layer-level, worked)
      |        |
      |        |  each eraser is one A x + b
      |        v
      |-- check with a fresh probe on erased test rows              (layer-level)
      |
      '-- hook A x + b into the running model at layer L,
          let it answer the 1,000 test sentences, score its replies  (model-level)
```

## 10. Where the code is

- Taking photographs and the original autoencoder: `train_smollm3.py`
- The 40-trial search: `search_smollm3_ae.py`; the honest check of it: `eval_ae_isolation.py`
- The recipe (section 6): `leace_baseline.py`
- The layer sweep, model-level test and controls: `erase_sweep.py`
- Running an `A x + b` inside the model: `fast_adapter.py`
- All findings with numbers: `FINDINGS.md`
