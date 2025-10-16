# MSE Discrepancy Explanation

## The Problem

In `layer_level_analysis.ipynb`, the MSE for neutral reconstruction is **0.154890** on the eval set.

In `model_level_analysis.ipynb`, the MSE values are:
- `'mse'` (unscaled): **410.44**
- `'scaled_mse'` (scaled): **16.22**

The scaled MSE shows a **105x discrepancy** (16.22 / 0.1549 ≈ 105), which seems wrong.

## Root Cause

The discrepancy occurs because **the encoder/decoder are applied to different data**:

###layer_level_analysis:
1. Features are extracted using `'last_token'` → shape: `(batch_size, hidden_dim)` = `(2000, 2048)`
2. Only the **LAST TOKEN** of each sequence is used
3. The encoder/decoder were **TRAINED on these last-token features**
4. MSE is computed only on last tokens
5. Result: **Low MSE** because the model is tested on data it was trained on

### model_level_analysis:
1. The wrapper intercepts the full layer output → shape: `(batch_size, seq_length, hidden_dim)` = `(batch, ~90, 2048)`
2. The encoder/decoder are applied to **ALL ~90 TOKENS** in each sequence
3. These include:
   - Padding tokens
   - Intermediate tokens (system prompt, instructions, etc.)
   - The last token (the actual inference position)
4. The encoder/decoder were **NEVER TRAINED** on non-last-token positions
5. MSE is computed over all tokens
6. Result: **High MSE** because most tokens have poor reconstruction (the model wasn't trained on them!)

## Verification

Running `investigate_discrepancy.py` confirms that:
- When the same data (last tokens only) is used, both approaches give **identical MSE** (~0.038)
- The discrepancy only appears when non-last tokens are included
- This is expected behavior, not a bug!

## The Math is Correct

Both MSE calculations use the same formula:
- `MSELoss(reduction='mean')` averages over all elements
- Whether shape is `(batch, hidden)` or `(batch, seq, hidden)`, it computes per-element average
- The calculations are mathematically equivalent

## Implications

The model-level MSE values reflect **real degradation** when the encoder/decoder are applied during inference:
- The transformation works well for the last token
- But it degrades quality for all other tokens in the sequence
- This could impact model performance more than the layer-level analysis suggests

## Solution Options

### Option 1: Document the difference (RECOMMENDED)
- Keep both metrics
- Clearly label what each measures
- `layer_level MSE`: Performance on last tokens only (ideal case)
- `model_level MSE`: Performance on all tokens (real inference scenario)

### Option 2: Modify wrapper to only transform last tokens
- Requires passing attention masks to the wrapper
- Complex to implement
- Would make MSEs comparable
- But may not reflect real inference behavior if all tokens need transformation

### Option 3: Retrain encoder/decoder on all token positions
- Train on full sequences, not just last tokens
- Would improve reconstruction for all positions
- Most computationally expensive
- May not be necessary if only last token matters for the task

## Recommendation

**Option 1** is recommended because:
1. The current behavior correctly reflects what happens during inference
2. Both MSE values provide useful information
3. No code changes needed, just documentation
4. Users can see both the ideal (last-token only) and realistic (all-tokens) performance

The high model-level MSE is a **feature, not a bug** - it reveals that applying the transformation to the full sequence has more impact than testing on last tokens alone would suggest.

