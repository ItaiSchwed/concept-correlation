# Erasing "funny" from a language model's mind: the story so far

This document is for someone who has never heard of this project. It walks through what we are
trying to do, how the experiment runs from start to finish, who checks what, and where we are stuck.

## The goal

A language model such as SmolLM3-3B can look at a sentence and tell whether it is funny. Somewhere
inside the model, that knowledge exists as numbers. We want to **find where "funny" lives and
erase it**, then check that the model can no longer tell. If we can do that, we have shown we
understand and control the concept, instead of just observing that the model happens to know it.

## The experiment, step by step

**Step 1: capture the model's thoughts.**
We take 10,000 sentences that people have labeled as humorous or not. We run each one through
SmolLM3-3B together with the question "is this funny?". Just before the model answers, we copy
its internal state: a list of 2,048 numbers taken from its last layer (layer 35 of 36) at the
last word. Think of it as a photograph of the model's mind at the moment it decides.
We split the photographs into 7,000 for training, 2,000 for validation (choosing settings) and
1,000 for testing (the final exam, used once).

**Step 2: train an autoencoder.**
An autoencoder is a pair of programs. The *encoder* squeezes a photograph into a code, and the
*decoder* rebuilds the photograph from the code. Ours is deliberately arranged so the code has
two parts:

- One special number, called the **annotation slot**, whose job is to hold "how funny is this".
- The other 2,047 numbers, which hold everything else about the sentence.

To force that arrangement, we train it on three goals at the same time:

1. *Rebuild accurately.* The decoder's output must look like the original photograph.
2. *Put humor in the annotation slot.* A tiny helper that reads only that one number must be
   able to guess the label. This helper is called the **puller**, because it pulls humor into the slot.
3. *Keep humor out of the other 2,047 numbers.* Another tiny helper reads only those numbers and
   tries to guess the label. This one is called the **adversary**. The encoder is rewarded
   when the adversary fails, and the adversary is trained at the same time to keep catching up.
   So the two are in a constant tug-of-war.

How strongly each goal counts is controlled by two dials, `lambda1` (the tug-of-war) and `lambda2` (the pull).

**Step 3: erase.**
For any photograph, we encode it, set the annotation slot to zero, and decode it. We call the
result the **neutral photograph**: the original with its humor slot wiped.

**Step 4: check that the humor is really gone from the neutral photograph.**
This is the hard part, and it is where we use outside judges. See the next section.

**Step 5 (final goal): put the neutral photograph back into the model.**
We insert it at layer 35 while the model reads a sentence, and see whether its answer changes.
So far this has barely moved the answers, which is consistent with the humor not really being erased.

## The classifiers: who reads what

A classifier is a small program that looks at some numbers and guesses "funny or not". We use
four of them, and they differ in what numbers they see and when they are trained. All of them try
to predict the same humor label.

| Name | What it looks at | When it is trained | What it is for |
|---|---|---|---|
| Puller | Only the one annotation number | Together with the autoencoder | Makes humor collect in that one number |
| Adversary | Only the other 2,047 code numbers | Together with the autoencoder, one small update after each batch | Is the opponent the encoder tries to fool |
| Frozen probe | A whole 2,048-number photograph | Once, on the original photographs, then never changed | Outside judge: after erasing, can this old classifier still spot humor? |
| Fresh probe | A whole neutral photograph (or the 2,047 code numbers) | Newly trained on the erased data, to convergence | Outside judge: can *any* classifier still find humor, given a fair chance? |

The first two exist to shape the training. The last two are the exam.

The frozen and fresh probes answer different questions. The frozen probe is sensitive to the
erased photographs looking slightly different from the originals: it can get confused and answer
"not funny" for everything, which scores as perfect erasure even though nothing was erased. The
fresh probe is trained on exactly the erased data, so it can only fail if the humor really is gone.
We therefore treat the fresh probe as the honest test.

Scores use MCC (Matthews correlation): 1 means perfect, 0 means no better than guessing. AUC is a
similar score where 0.5 means guessing and 1.0 means perfect.

## What we tried to improve it

The first AE reused settings tuned on a different model (Qwen). It reconstructed well but left a
lot of humor in place. So we ran a 40-trial automatic search (Optuna) over the training settings.
Each trial trained an autoencoder and was scored on validation data by two numbers: how badly the
adversary did, and how badly the frozen probe did on the neutral photographs. Lower was "better".

## What the search found, and what the honest test says

Numbers on the 1,000 held-out test sentences.

| What we measured | Original settings | Search winner |
|---|---|---|
| Adversary MCC (as logged during training) | 0.76 | 0.20 |
| Frozen probe MCC on neutral photographs | 0.49 | 0.00 |
| **Fresh probe MCC on neutral photographs, mean of 5 runs** | **0.978** | **0.979** |
| **Fresh probe MCC on the 2,047 code numbers, mean of 5 runs** | **0.979** | **0.978** |
| Rebuild error (lower is better, mean of 5 runs) | 0.026 | 0.067 |

By the search's own scoring, the winner looks like a breakthrough. By the fresh probe, it removed
nothing: a classifier trained on the erased data reads humor as well as it reads the raw photographs
(0.976). The search winner also rebuilds the photographs worse and varies more between runs.

## Why we think the search was fooled

These are working explanations, not yet proven.

- **The adversary is easy to beat.** It is a single straight-line classifier that gets one small
  update per batch. The encoder only has to beat that classifier as it is right now. It can do so by
  re-encoding humor in a different direction, which a freshly trained classifier simply finds again.
- **The encoder is rewarded for making the adversary wrong, not for making it unsure.** The cheapest way
  to be wrong is to flip the signal, which hides nothing. A hint of this: the frozen probe's
  ranking of funny versus not funny came out *reversed* (AUC well below 0.5) on erased photographs.
- **The search measured the things that can be fooled.** The adversary and the frozen probe were the
  scores, so the search found settings that fool them.
- **Two settings were doing nothing.** The two "ratio" settings (`training_ratio` and
  `adversarial_training_ratio`) repeat the same update on the same batch. The gradient is identical
  each time, so changing them only changes rounding noise. We confirmed that runs with ratios 1, 3 and 5
  differ only within normal run-to-run noise. The search spent effort exploring dials that do nothing.

## Open question

Does the training recipe or the scoring need to change, or both? Ideas, cheapest first:

1. Work out what is achievable. Our autoencoder is just straight-line maps, so a closed-form linear
   erasure of the humor direction gives a reference for the best a linear method can do, with no training at all.
2. Score the search with the fresh probe, which is the metric we actually care about.
3. Make the adversary harder to fool: retrain it fully every so often, and reward the encoder for making it
   unsure (a coin flip) instead of wrong.
4. Remove the two do-nothing settings from the search.

## Where things are

- Code to extract, train and evaluate: `adapter_speed/train_smollm3.py`
- The 40-trial search: `adapter_speed/search_smollm3_ae.py`; its results are under
  `adapter_speed/artifacts/smollm3_3b_layer35_last_token/optuna/`
- The honest fresh-probe comparison: `adapter_speed/eval_ae_isolation.py`; its output is
  `adapter_speed/results/ae_isolation_comparison.json`
- Earlier results and the model-selection story: `adapter_speed/SMOLLM3_AE_RESULTS.md`
