# Research Evolution: Concept Disentanglement in Neural Language Models

## 1. Research Proposal

### Objective
Isolate a semantic concept (e.g., humor) into a single latent dimension of neural representations, enabling complete concept removal through targeted manipulation.

### Method
Train an adversarial autoencoder with three components:
- **Encoder**: Maps input X → latent space Z
- **Decoder**: Reconstructs Z → X̂
- **Adversarial Classifier**: Attempts to predict concept from Z (excluding annotation dimension)

### Multi-Objective Loss
```
Total Loss = Reconstruction Loss 
           - λ₁ × Adversarial Loss (minimize adversarial's success)
           + λ₂ × Puller Loss (maximize annotation dimension's predictive power)
```

### Success Criteria
**Proof of true concept isolation**: Zeroing the annotation dimension should cause:
- **Dramatic concept removal** (MCC/F1 drops to near-random)
- While **random noise** with equivalent MSE only causes **mild degradation**

This differential impact proves the concept is truly isolated, not just randomly distributed.

---

## 2. First Implementation: Fixed Position Approach

### Layer-Level Training
- Extracted hidden states from layer 27 of Qwen3-1.7B
- Trained autoencoder on **single token position** (e.g., last token) or **aggregated representations** (mean/max pooling)
- **Result**: ✓ Good distinguishability (F1 ≈ 0.91, MCC ≈ 0.87)

### Model-Level Testing
- Wrapped live model to apply transformation during inference
- Set annotation dimension to 0 to remove concept
- Compared against random noise control

### Implementation Files
- `layer_level_analysis.ipynb`: Training on extracted states
- `model_level_analysis.ipynb`: Deployment validation
- `data_preperation.py`: Feature extraction

---

## 3. First Problem: Training-Inference Mismatch

### The Core Issue
**Concepts are distributed across multiple token representations in a sequence.**

### The Impossible Trade-off

| Approach | Training Data | Inference Target | Problem |
|----------|--------------|------------------|---------|
| **Aggregated** | Mean/max of all tokens | Individual tokens | ❌ Poor reconstruction (trained on aggregate, applied to individuals) |
| **Single Position** | One token (e.g., last) | Same position only | ❌ **Leakage** (concept exists in other untransformed tokens) |
| **Single Position** | One token (e.g., last) | All tokens | ❌ Poor reconstruction (trained on one, applied to all) |

### Two Conflicting Constraints
1. **Complete concept removal** → Must transform ALL concept-carrying tokens (else leakage)
2. **High-quality reconstruction** → Training and inference data must match (else high MSE/noise)

**Conclusion**: Fixed-position approaches cannot satisfy both constraints simultaneously.

### Documentation
- `LEAKAGE_DISTINGUISHABILITY_TRADE_OFF.md`: Detailed analysis of the problem

---

## 4. Second Implementation: Selective Token Transformation

### The Insight
**Train on exactly the concept-carrying tokens, transform exactly those same tokens during inference.**

### The Approach

#### Phase 1: Identification
- Use a threshold-based method to identify which tokens carry the concept
- This varies per sentence (different positions, different counts)

#### Phase 2: Training
- Extract representations only from identified concept-carrying tokens
- Train autoencoder on this selective dataset
- **Expected**: High distinguishability (concept is present in training data)

#### Phase 3: Inference
- For each test sentence:
  1. Identify concept-carrying tokens (same method as training)
  2. Transform only those tokens through encoder-decoder
  3. Leave non-concept tokens unchanged

### Expected Benefits
- ✓ No leakage (all concept tokens transformed)
- ✓ Good reconstruction (training-inference consistency)
- ✓ Minimal unnecessary noise (non-concept tokens untouched)

### Implementation Files
- `selective_token_pipeline.ipynb`: Selective transformation implementation

---

## 5. Second Problem: Inter-Token Relational Information

### The Discovery
Even with selective token transformation, **the threshold creates an unsolvable trade-off**:

| Threshold | Distinguishability | Leakage | Overall Result |
|-----------|-------------------|---------|----------------|
| **High** | ✓ High (more concept-carrying tokens selected) | ❌ High (many tokens left untransformed) | ❌ Concept leaks through |
| **Low** | ❌ Low (fewer concept-carrying tokens selected) | ✓ Low (most tokens transformed) | ❌ Concept poorly isolated |

### The Root Cause
**Concept information exists in the relationships between tokens, not just within individual tokens.**

Even when transforming each individual "informative" token:
- The transformation removes concept information from each token in isolation
- But **concept information encoded in inter-token relationships persists**
- The model can still reconstruct the concept from the patterns of relationships

### Why Individual Token Transformation Fails
```
Original:     [Token_1] ←→ [Token_2] ←→ [Token_3]
                  ↓            ↓            ↓
              humor info    humor info   humor info
                  ↓            ↓            ↓
             relationships encode humor patterns

Transformed:  [Token_1'] ←→ [Token_2'] ←→ [Token_3']
                  ↓             ↓            ↓
              no humor      no humor     no humor
                  ↓             ↓            ↓
             relationships still encode humor patterns! ❌
```

### The Fundamental Limitation
**Per-token transformation cannot address holistic, sequence-level concept encoding.**

The concept is not just in individual token representations—it's in:
- Token-to-token interactions
- Sequential patterns
- Attention patterns
- Emergent sequence-level properties

---

## 6. Conclusion: The Need for Holistic Solutions

### What We Learned
1. ✓ Concept isolation is possible at layer-level with good distinguishability
2. ✗ Fixed-position approaches suffer from training-inference mismatch
3. ✗ Selective per-token approaches cannot capture inter-token relational information
4. → **A more holistic, sequence-aware solution is needed**

### Open Questions
- How to transform representations while preserving/removing inter-token relationships?
- Should the transformation operate on entire sequences rather than individual tokens?
- Can we use attention mechanisms to identify and manipulate relational concept information?
- Is a sequence-to-sequence transformation approach necessary?

---

## Summary Table: Evolution of Approaches

| Approach | What's Transformed | Distinguishability | Leakage | Reconstruction | Fatal Flaw |
|----------|-------------------|-------------------|---------|----------------|------------|
| **Fixed Position** | Single token or aggregate | ✓ High | ❌ High | ❌ Poor | Training-inference mismatch |
| **Selective Tokens** | Concept-carrying tokens | ⚠️ Threshold-dependent | ⚠️ Threshold-dependent | ✓ Good | Cannot capture inter-token relationships |
| **Holistic (needed)** | Sequence-level transformation | ? | ? | ? | To be explored |

The path forward requires moving beyond per-token transformations to sequence-level approaches that can manipulate both individual representations and their relational patterns.

