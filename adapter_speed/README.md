# Adapter speed research

**Question:** when the concept adapter (the autoencoder hooked into layer 27) is added, the model
becomes much slower. How do we make it almost as fast as the original model?

**Short answer:** the adapter's own math was never the problem (1–2% of a decode step). The
slowdown comes from three other things, all fixable, and with the fixes the adapter model runs at
**1.01× the raw model's time** (155 ms vs 154 ms per batch of 8).

> **Caveat, read this first.** I could not download Qwen3-1.7B (the security guard blocked the
> Hugging Face download as "Model not approved"). Speed depends on tensor shapes, not weight values,
> so all timings use a **random-weight model with Qwen3-1.7B's exact architecture**, together with
> your **real trained adapters**. Latencies and "is the fast version numerically the same" are
> trustworthy. Anything about *answer quality* (MCC/F1 on humor) is **not** tested here.
> Machine: Apple M5 Max, 48 GB, MPS, bf16. Timing noise on this laptop is about ±5–10% for
> end-to-end runs, which is why the tiny effects are measured with `micro.py` instead.

## Where the time actually goes (notebook eval loop, batch of 8, 96-token prompts)

| scenario | ms / batch | vs raw |
|---|---|---|
| A. raw model, notebook harness | 235 | 1.00× |
| **B. `ae_all_steps` exactly as in the notebook** | **490** | **2.09× slower** |
| C. fused adapter + extra forward removed, still junk output | 399 | 1.70× |
| **D. fused adapter + extra forward removed + junk output fixed** | **155** | **0.66×** |
| E. fused adapter on the prompt only, extra forward removed | 157 | 0.67× |
| F. raw model with the extra forward removed | 154 | 0.66× |

(`harness_cost.py`.) D vs F is the real adapter overhead: **155 vs 154 ms = 1.01×.**

The 2.09× in row B breaks down as:

1. **Junk generation (about 95% of the gap between A and B: +244 of +255 ms).** With the adapter on every generated token,
   the model emits garbage (`not建档立卡一带一路…`) and never produces its end-of-answer token, so every
   batch runs all 10 steps instead of stopping after ~3. This is in your stored results: raw answers
   average 6.5 characters, `ae_all_steps` answers average 35.6. It is not slow code, it is the
   adapter breaking the generated tokens (the MSE ≈ 2000 problem). **Fixing the speed here means
   fixing that, or not editing generated tokens.**
2. **A throw-away forward pass on every batch.** `generate_responses` first runs
   `model(..., output_hidden_states=True)` and discards the result, only to print an MSE. That costs
   about 80 ms per batch (35% of the raw time) for *every* wrapper including the raw model.
3. **The adapter code itself (small).** 0.5–0.9 ms per call in the notebook version (see below).

## The adapter's own cost, measured in isolation (`micro.py`, one call at a time)

| adapter version | per call | share of one decode step (38 ms) |
|---|---|---|
| notebook `AETransformation` (with torch.compile) | 0.50–0.70 ms | 1.3–1.9% |
| notebook, without torch.compile | 0.50–0.88 ms | 1.3–2.3% |
| `lean` (no metrics/syncs/clone, still 2 matrix multiplies) | 0.11–0.18 ms | 0.3–0.5% |
| **`fused` (one matrix multiply)** | **0.04–0.07 ms** | **0.1–0.2%** |

## Options tried, and what happened

| # | idea | result |
|---|---|---|
| 1 | Strip metrics, `.item()`/`.tolist()` GPU→CPU syncs, full-tensor `.clone()`, and the unbounded Python lists (`lean`) | **Works**, 4–6× cheaper per call. Numerically identical to the notebook. |
| 2 | **Fold encoder+decoder into one matrix** (`fused`) | **Works, best.** ~10–15× cheaper per call. Exact (see below). |
| 3 | Run the single matrix multiply in fp32 (`fused_fp32`) | Works, slightly more precise, costs +0.01 ms. Optional. |
| 4 | Apply only on the prompt, never on generated tokens (`only_prefill`) | **Works**, zero decode cost, and avoids the junk-generation problem. Changes what is being tested. |
| 5 | Delete the throw-away `output_hidden_states` forward | **Works**, −80 ms per batch (affects raw too). |
| 6 | Make the junk output stop (fix the generated-token MSE) | **The biggest win (−244 ms per batch)**, but it is the research problem itself, not an engineering fix. |
| 7 | `torch.compile` on the notebook's encoder/decoder (`reduce-overhead`) | **No speedup** (≈ same as without), +0.5 s cold start. That mode is built for CUDA graphs, not MPS. |
| 8 | `torch.compile` on the fused matrix multiply | **No speedup** (330 vs 330 ms). `dynamic=True` **crashes** on the norm adapter (`InductorError`), and a crash poisons the whole process (every later call fails, even without compile). Not worth the risk. |
| 9 | CUDA graphs | Not applicable on MPS. |
| 10 | Fold the adapter into the layer weights | Not exact: the next operation after layer 27 is RMSNorm, which is not linear. Skipped. |
| 11 | Low-rank factorisation of the fused matrix | Pointless: it is already 0.05 ms. |

Why `fused` is exact: with the annotation dimension fixed to a constant (0 for "neutral", the
bounds for "positive"/"negative"), encode → fix → decode is an affine function of the input,
`x' = A x + b`, so it can be precomputed once. This also holds with the `scale` preprocessing
(`A = diag(s) A_t diag(1/s)`) and with the `norm` preprocessing (RMSNorm is positively homogeneous,
so `x' = A_t x + rms(x)·b_t`). See `fold_ae` in `fast_adapter.py`.

## Is the fast version the same answer? (`verify.py`)

Compared against exact fp32 math on a right-padded batch with mixed lengths. Error is as a share of
the intervention itself (how much the adapter changes the hidden state), at the edited position:

| adapter | notebook version | `lean` | `fused` | `fused_fp32` |
|---|---|---|---|---|
| plain (latent 2048) | 0.18% | 0.18% | 0.17% | 0.12% |
| norm (latent 512) | **0.74%** | 0.74% | **0.05%** | 0.03% |
| scale (latent 4096) | 0.21% | 0.21% | 0.17% | 0.12% |

Every position the adapter should not touch stays **bit-identical** to the raw model, in every
variant. `fused` is as close or closer to the exact math than the notebook (for `norm`, the
notebook's bf16 rounding of the RMS value is the larger error).

## Recommendation

1. Use `FusedAdapter` from `fast_adapter.py` (it is a drop-in for the forward hook, ~20 lines to
   switch, usage in the file header). Keep it eager (no `torch.compile`).
2. Delete the `output_hidden_states=True` forward from `generate_responses`, and compute the MSE
   only when you actually need it (a separate diagnostic pass).
3. For real speed on `ae_all_steps`, fix the generated-token problem (research), or evaluate with
   the prompt-only intervention.
4. Only load the model once and re-install hooks per wrapper (the notebook reloads it for every
   wrapper type; I could not measure that here without the real weights).

## Side finding that matters for the research: `ae_input_only` never edits anything in generate()

`check_input_only.py` replays the harness's exact flag sequence: the AE runs once in the
throw-away forward and **0 times inside `generate()`**. Cause: `generate_responses` sets
`set_is_generation_step(True)` before calling `generate`, and with `apply_only_to_input=True`
`AETransformation.transform` returns early on every step of that call, *including the prompt step*.
Your stored hook counters agree (1 hook call per batch for `ae_input_only`, 11 for `ae_all_steps`).
So the "input only" row in the results (and the PDF's MCC 0.404 / 73% valid) most likely measured an
unmodified model. Worth re-running with the fixed prompt-only hook (`only_prefill=True`).

## Files

| file | purpose |
|---|---|
| `fast_adapter.py` | the production `FusedAdapter` (+ `fold_ae`, last-token indexer; supports `padding_side="left"`) |
| `variants.py` | research variants: notebook baseline, `lean`, and the registry |
| `common.py` | random-weight Qwen3-1.7B builder, adapter loader, sync-correct timer |
| `verify.py` | numerical exactness vs fp32 truth |
| `micro.py` | cost of one adapter call in isolation |
| `bench.py` | end-to-end `generate()` timing (noisy, ±5–10%) |
| `harness_cost.py` | the notebook eval-loop breakdown |
| `compile_probe.py` | `torch.compile` on MPS, one subprocess per case |
| `check_input_only.py` | the `ae_input_only` check |
| `results/` | raw numbers from `bench.py` |

Run from this folder with the repo venv: `../venv/bin/python <script>.py`.

## Not done / still to confirm with the real weights

- Humor MCC/F1 with the fused adapter (should be identical to ~0.1% of the intervention, but
  untested on real Qwen).
- Model reload cost per wrapper in the notebook.
- Whether real Qwen emits EOS with the prompt-only intervention (the 3-step assumption comes from
  your stored responses, not from a live run).
