# Raw-model humor evaluation

## Setup

- **Data:** the existing fixed test split, 1,000 examples from the project cache's underlying deterministic split (29.7% positive); each model saw the same raw sentences.
- **Prompt:** one-word humor classification via each model's local chat template; greedy decoding, 12-token cap. SmolLM3 thinking disabled. Eager attention was required on MPS: SDPA emitted `!!!!!` for padded rows in SmolLM3.
- **Runtime:** Apple M5 Max, MPS, bf16. Final six-model run used the isolated Python 3.12 / Transformers 5.24.1 environment; SmolLM3 and Granite were also tested successfully earlier under the repo's Transformers 4.57.1.
- **Metric treatment:** valid label must begin the response as `Humorous` or `Not` (including tokenizer-concatenated forms such as `NotThe...`). F1 baseline is always-Humorous, evaluated on the same valid subset. MCC significance is a one-sided label-permutation test against zero. F1 delta significance is a paired randomization test against always-Humorous. 5,000 permutations (minimum reportable p=0.0002); 2,000 bootstrap replicates for 95% CIs.

## Results

| Model | Valid | F1 (95% bootstrap CI) | Always-Humorous F1 | ΔF1 vs baseline (95% CI) | p(ΔF1) | MCC (95% CI) | p(MCC > 0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM3-3B** | 1000/1000 | **0.870** (0.840–0.897) | 0.458 | **+0.412** (0.378–0.448) | **0.0002** | **0.814** (0.773–0.852) | **0.0002** |
| Google Gemma 4 E4B | 999/1000 | 0.767 (0.722–0.806) | 0.458 | +0.309 (0.255–0.360) | 0.0002 | 0.725 (0.679–0.766) | 0.0002 |
| Phi-4-mini-instruct | 992/1000 | 0.684 (0.646–0.719) | 0.452 | +0.232 (0.206–0.258) | 0.0002 | 0.551 (0.507–0.594) | 0.0002 |
| Granite 3.3 2B Instruct | 1000/1000 | 0.216 (0.157–0.279) | 0.458 | −0.242 (−0.309–−0.174) | 1.0000 | 0.297 (0.248–0.346) | 0.0002 |
| Granite 4.0 micro | 1000/1000 | 0.211 (0.153–0.271) | 0.458 | −0.247 (−0.314–−0.178) | 1.0000 | 0.293 (0.244–0.341) | 0.0002 |
| Ministral 3 3B Instruct | 1000/1000 | 0.000 (0.000–0.000) | 0.458 | −0.458 (−0.492–−0.425) | 1.0000 | 0.000 (0.000–0.000) | 1.0000 |

A small syntax issue in table ranges: all intervals are [lower, upper].

## What to use for the adapter study

**Use SmolLM3-3B first.** It is the strongest raw model in this evaluation, produces parseable labels consistently, is an ordinary decoder-only model, and its 2048 hidden size matches the existing trained autoencoder. Disable its reasoning mode for this classification prompt. Re-train the AE on SmolLM3 activations before claiming any adapter result; the Qwen-trained transformation cannot be applied to a different model's representation space just because the dimensions match.

Gemma 4 is a strong second candidate (MCC 0.725) but has 2560 hidden dimensions and a nested multimodal model class, so it needs adapter-shape and hook-path work. Phi-4-mini is also a useful alternate, though it often explains its label and has 99.2% valid responses at the strict 12-token cap. Granite's positive MCC indicates some association, but its F1 is substantially below the trivial always-positive classifier. Ministral generated only `Not` on this prompt and is not useful for this task as currently configured.

## Caveats

1. **This establishes a raw-model benchmark, not an adapter result.** No adapter was applied to these models. The adapter must be trained on the selected model's own layer states, and then compared against its raw baseline.
2. **The prompts differ from the prior 80-example benchmark and from Qwen's tokenizer formatting.** This uses each model's chat template with the same task wording and raw test sentence. Scores are meaningful for selecting a base model in this setup, not a direct apples-to-apples comparison with old notebook scores.
3. **F1 must be compared with always-Humorous, not coin-flip F1.** The 29.7% positive rate makes that baseline about 0.458.
4. **Granite's MCC is statistically nonzero but operationally weak:** its classifier is heavily biased toward Not, hence the poor F1.
5. **Ministral failure may be a prompt/template mismatch, not a fundamental capability limit.** The current exact-one-word prompt led to all-Not outputs.
6. Scores are zero-shot and use fixed greedy decoding. Prompt tuning would create another comparison condition and should be done on validation data, not the held-out test set.

## Reproduction

```bash
# Original env handles SmolLM3 and the Granite models
../venv/bin/python eval_humor.py --models smollm3 granite4micro granite33 --limit 1000

# New architectures / model code
./.venv-modern/bin/python eval_humor.py --models phi4mini ministral3 gemma4 --limit 1000
```

Per-model JSON and logs are under `results/`; the executable evaluation is `eval_humor.py`.
