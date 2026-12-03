# Base-model selection for the adapter study

## Decision

Use **`HuggingFaceTB/SmolLM3-3B`**. It was the strongest model we could run locally on the fixed humor test split while remaining a plain decoder-only model. Its final layer has hidden size 2048, matching the Qwen layer width and making the adapter's shape straightforward. The Qwen autoencoder weights are **not transferable**: same width does not mean same representation basis. The AE must be newly trained on SmolLM3's own activations.

## Candidate models and evidence

All six models were downloaded locally after the configs were allowed through the corporate proxy. They were evaluated zero-shot on the same existing 1,000-example held-out test split (29.7% positive), using each model's local chat template and greedy decoding. We used the correct trivial F1 baseline, always-Humorous, rather than coin-flip F1. MCC tests are one-sided permutation tests against zero; F1-delta tests are paired randomization tests against always-Humorous. Intervals are percentile bootstrap 95% CIs (2,000 replicates); p-values use 5,000 permutations (smallest reportable p=0.0002).

| Model | Origin | Hidden / layers | Hook shape | Valid | F1 (95% CI) | Always-Humorous F1 | ΔF1 vs baseline (95% CI), p | MCC (95% CI), p(MCC>0) | Decision |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| **SmolLM3-3B** | Hugging Face (France) | **2048 / 36** | Plain CausalLM | 1000/1000 | **0.870** (0.840–0.897) | 0.458 | **+0.412** (0.378–0.448), p=0.0002 | **0.814** (0.773–0.852), p=0.0002 | **Selected** |
| Google Gemma 4 E4B | US | 2560 / 42 | Multimodal conditional-generation wrapper | 999/1000 | 0.767 (0.722–0.806) | 0.458 | +0.309 (0.255–0.360), p=0.0002 | 0.725 (0.679–0.766), p=0.0002 | Strong backup, more wrapper work |
| Phi-4-mini-instruct | US | 3072 / 32 | Plain Phi3ForCausalLM | 992/1000 | 0.684 (0.646–0.719) | 0.452 | +0.232 (0.206–0.258), p=0.0002 | 0.551 (0.507–0.594), p=0.0002 | Good backup, verbose answers |
| Granite 3.3 2B Instruct | US | 2048 / 40 | Plain CausalLM | 1000/1000 | 0.216 (0.157–0.279) | 0.458 | −0.242 (−0.309–−0.174), p=1 | 0.297 (0.248–0.346), p=0.0002 | MCC signal but poor F1 |
| Granite 4.0 micro | US | 2560 / 40 | Attention-only Granite decoder | 1000/1000 | 0.211 (0.153–0.271) | 0.458 | −0.247 (−0.314–−0.178), p=1 | 0.293 (0.244–0.341), p=0.0002 | MCC signal but poor F1 |
| Ministral 3 3B Instruct | France | 3072 / 26 | Multimodal wrapper | 1000/1000 | 0.000 | 0.458 | −0.458, p=1 | 0.000, p=1 | Says Not for every item with this prompt |

## Why SmolLM3 won

- Best raw humor performance: MCC 0.814 and F1 0.870.
- Its F1 exceeds the always-Humorous baseline by 0.412 (paired p=0.0002); MCC is far above zero (p=0.0002).
- 100% of responses began with a recognized label.
- Standard decoder-only model and layer stack; easier to hook than multimodal alternatives.
- Hidden size 2048 matches the project's current Qwen experiments, but the AE still has to be retrained on SmolLM3 activations.

## Method caveats

- This is zero-shot performance under the tested prompt, not a universal model ranking. Granite's positive MCC but low F1 reflects its severe Not bias. Ministral's all-Not behavior might be a prompt/template mismatch.
- SmolLM3's padded batched generation on MPS produced punctuation with the default SDPA backend. Setting `attn_implementation="eager"` eliminated that issue; the final evaluation used eager attention and left padding.
- The original evaluation measures labels only when the response starts with Humorous or Not; invalid responses are separately counted. The trained-model evaluation will additionally show an invalid-as-Not conservative score.
- These results only select a base model. They do not show concept removal or adapter success. Those require a new AE trained on SmolLM3 hidden states and controlled model-level comparisons.

Raw output JSON: `results/humor_<model>.json`; runner: `eval_humor.py`.
