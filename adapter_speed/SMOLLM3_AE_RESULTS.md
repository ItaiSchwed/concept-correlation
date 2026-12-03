# SmolLM3-3B model selection, AE training, and full-model results

## Decision and model-selection evidence

The base model is **`HuggingFaceTB/SmolLM3-3B`**. It was selected from six downloaded US/European candidates using the same 1,000-example held-out humor test split, one-word greedy classification, and each model's chat template. The correct trivial F1 baseline on this set is always-Humorous, F1=0.458. MCC was tested against zero; the F1 delta was tested against always-Humorous. 5,000 permutations and 2,000 bootstrap samples were used (smallest reportable p=0.0002).

| Model | Hidden / layers | Valid | F1 | ΔF1 vs always-Humorous | p(ΔF1) | MCC | p(MCC>0) | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **SmolLM3-3B** | 2048 / 36 | 1000/1000 | **0.870** (0.840–0.897) | **+0.412** (0.378–0.448) | **0.0002** | **0.814** (0.773–0.852) | **0.0002** | Selected: strongest, standard decoder, matching 2048 width |
| Google Gemma 4 E4B | 2560 / 42 | 999/1000 | 0.767 (0.722–0.806) | +0.309 (0.255–0.360) | 0.0002 | 0.725 (0.679–0.766) | 0.0002 | Strong second; multimodal wrapper |
| Phi-4-mini-instruct | 3072 / 32 | 992/1000 | 0.684 (0.646–0.719) | +0.232 (0.206–0.258) | 0.0002 | 0.551 (0.507–0.594) | 0.0002 | Good but often verbose |
| Granite 3.3 2B Instruct | 2048 / 40 | 1000/1000 | 0.216 | −0.242 | 1.0 | 0.297 | 0.0002 | Positive MCC but poor F1 |
| Granite 4.0 micro | 2560 / 40 | 1000/1000 | 0.211 | −0.247 | 1.0 | 0.293 | 0.0002 | Positive MCC but poor F1 |
| Ministral 3 3B Instruct | 3072 / 26 | 1000/1000 | 0.000 | −0.458 | 1.0 | 0.000 | 1.0 | Said Not for every example with this prompt |

SmolLM3 was also the cleanest integration target: `SmolLM3ForCausalLM`, ordinary `model.model.layers[i]`, hidden size 2048, and no multimodal nesting. On MPS, padded batch generation required eager attention: SDPA yielded punctuation-only responses. The final model-selection run used eager attention and left padding. Full details and per-model JSON are in `MODEL_SELECTION.md` and `results/humor_*.json`.

## AE training setup

- **Base model:** SmolLM3-3B, local copy in `~/hf_models/HuggingFaceTB__SmolLM3-3B`.
- **Layer:** last decoder block, index 35 of 36.
- **Pooling:** actual final non-padding token of the same classification prompt used for extraction.
- **Data:** same deterministic 10,000-example source sample and 70/20/10 split: 7,000 train, 2,000 eval, 1,000 test; class rates 31.9%, 31.5%, 29.7% positive.
- **Activation size:** 2048; no input scaling, matching the Qwen `layer_27_last_token_pooling` run.
- **AE:** freshly trained on SmolLM3 states; it does not reuse the Qwen weights.
- **Recipe:** 100 epochs and the exact saved winning hyperparameters from Qwen's layer_27 last-token run (rather than another 200-trial search). The trained AE picks best epoch 93.
- **Runtime:** Apple M5 Max, MPS, bf16.

The extraction produced `(7000,2048)`, `(2000,2048)`, `(1000,2048)` tensors. Hidden-state cache and model live under `artifacts/smollm3_3b_layer35_last_token/`.

## Layer-level results and plots

A separate linear probe was trained on original SmolLM3 training activations, then evaluated on the held-out test split. These reproduce the Qwen notebook's core plot: probe logits for original, full reconstruction, neutral (annotation zeroed), positive and negative interventions. A second histogram shows the learned annotation coordinate. Positive and negative settings use the train-set 99th/1st percentile bounds, matching the Qwen notebook.

| Representation | F1 | MCC | MSE from original |
|---|---:|---:|---:|
| Original | 0.957 | 0.940 | 0 |
| Reconstructed | 0.940 | 0.916 | 0.0219 |
| Neutral (annotation=0) | 0.553 | 0.487 | 0.0325 |
| Forced positive (99th-percentile annotation) | 0.458 | 0.000 | 0.0540 |
| Forced negative (1st-percentile annotation) | 0.000 | 0.000 | 0.0437 |

The original and reconstructed representations remain strongly classifiable, so reconstruction is good. **But zeroing the annotation leaves MCC 0.487. This AE has not isolated humor from the main coordinates.** Forcing either extreme also harms the probe. These layer-level results alone do not demonstrate successful concept isolation.

Plots and table:
- `artifacts/smollm3_3b_layer35_last_token/layer_probe_separation.png`
- `artifacts/smollm3_3b_layer35_last_token/annotation_dimension.png`
- `artifacts/smollm3_3b_layer35_last_token/layer_metrics.csv`
- Annotation values: `artifacts/smollm3_3b_layer35_last_token/test_annotation.csv`

AE's own selected-epoch test metrics (as logged by the original trainer): reconstruction MSE 0.02185; puller F1/MCC 0.949/0.928; adversarial F1/MCC 0.806/0.761; neutral probe F1/MCC 0.550/0.484. The high adversarial probe score is another direct sign that concept information remains in `z_main`.

## Full-model generation results

Compared on all 1,000 test sentences using greedy generation, batch size 2, left padding, eager attention and a 12-token cap:

| Condition | Valid responses | F1 / MCC on valid responses | F1 / MCC counting invalid as Not | Time | Mean generated tokens |
|---|---:|---:|---:|---:|---:|
| Raw | 99.4% | 0.828 / 0.752 | 0.827 / 0.750 | 94.2 s | 3.53 |
| Matched Gaussian noise | 48.9% | 0.767 / 0.701 | 0.410 / 0.349 | 229.0 s | 11.35 |
| **Fused AE, prompt/prefill only** | **99.8%** | **0.832 / 0.757** | **0.832 / 0.757** | **100.7 s (1.07× raw)** | **3.83** |
| Fused AE, all decode steps | 59.7% | 0.000 / 0.000 | 0.000 / 0.000 | 220.3 s (2.34× raw) | 12.00 (cap) |

The prefill-only adapter's F1 delta versus raw, with invalid responses counted as Not, is **+0.005** (paired bootstrap 95% CI −0.026 to +0.037; paired p=0.745). It preserves model speed and output validity, but barely changes classification. This is consistent with incomplete layer-level isolation and/or later attention pathways restoring information. Do not claim that this run proves concept removal.

The all-steps adapter produces long malformed strings (mean 78 characters) and all responses hit the 12-token cap. Its 2.34× evaluation wall-clock is **output-length damage**, not adapter matrix math. The fast one-matmul hook itself was previously microbenchmarked at ~0.05 ms/call; prefill-only end-to-end was only 6.9% slower than raw here.

### Control caveat

Prompt-only neutral reconstruction MSE is 0.0325. The matched-noise control estimates the AE's per-example residual MSE **at each layer invocation**, including out-of-distribution decode states; its measured average target/realized MSE was about 1.580. This is much larger than prompt MSE because generated-token layer states differ from prompt states. The noise control therefore makes outputs longer and less valid. This is useful evidence that generated states are a distribution mismatch, but it is not an MSE-matched control to the *prompt-only AE*; use the per-invocation interpretation when comparing all-steps interventions.

## Speed fixes applied

- Uses `FusedAdapter`: pins the annotation coordinate and folds linear encoder+decoder into one matrix plus bias; no `torch.compile`.
- Transforms only the final real prompt position for prefill-only, and uses the last position during one-token decode.
- Uses left padding so Hugging Face generation and the adapter both operate on the actual final input token.
- Uses eager attention on MPS to avoid the SDPA padded-batch punctuation bug.
- Removes the diagnostic extra full-model forward and reports generated-token counts, valid rate, invalid-as-Not metrics, and latency.
- Compares the raw model, matched random-direction noise, prompt-only AE, and all-step AE.

## Files and reruns

- Pipeline: `train_smollm3.py`
- Model selection: `MODEL_SELECTION.md`
- Cached activations and AE: `artifacts/smollm3_3b_layer35_last_token/`
- Full generation JSON/responses: `results/smollm3_model_level.json`, `results/smollm3_model_level_responses.dill`
- Logs: `results/smollm3_extract.log`, `smollm3_train.log`, `smollm3_layer_eval.log`, `smollm3_model_full.log`

Run stages from repo root:

```bash
venv/bin/python adapter_speed/train_smollm3.py --stage extract
venv/bin/python adapter_speed/train_smollm3.py --stage train
venv/bin/python adapter_speed/train_smollm3.py --stage layer-eval
venv/bin/python adapter_speed/train_smollm3.py --stage model-eval
```

## Bottom line

SmolLM3 is a strong raw classifier, and the fast prompt-only intervention preserves its output quality at about 1.07× raw runtime. **The reproduced AE training recipe does not isolate the concept well enough yet:** probe MCC remains 0.487 after zeroing the annotation coordinate, and full-model prompt-only F1 is statistically indistinguishable from raw. Applying the transform on every generated token destroys the output and forces max-length decoding. Next work should improve isolation (e.g. target/regularize adversarial removal, examine earlier layer or pooling), then repeat the same held-out model-level test. For now the performance/speed result is good; the concept-removal hypothesis is not established.
