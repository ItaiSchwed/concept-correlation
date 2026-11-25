# Selective Token Transformation: Problem & Solution

## The Problem: Training-Inference Mismatch

### The Fundamental Challenge

To remove a semantic concept from a language model's internal representations, we need to:

1. **Train a transformation** that isolates the concept into one dimension
2. **Apply that transformation** during inference to remove the concept

The critical requirement is: **the representations we train on must match the representations we transform during inference**.

### Why The Mismatch Occurs

In a language model, each sentence is processed as a sequence of token representations. The semantic concept we want to remove (like "humor") is **distributed across multiple token representations** within that sequence.

**Some tokens carry the concept, some don't.**

When extracting training data, we must choose:
- A single aggregated representation (like the final output after processing the whole sequence)
- A single position (like the last token)
- Multiple positions (like several tokens)

When applying the transformation during inference, we must decide:
- Which token representations to transform?

**The mismatch:** If what we transform doesn't match what we trained on, one of two failures occurs.

---

## The Two-Sided Failure

### Failure Mode 1: Incomplete Concept Removal (Leakage)

If we train on representations that contain the concept, but during inference we only transform a subset of the tokens:
- The untransformed tokens still carry concept information
- The concept "leaks through" these untransformed paths
- **Result**: The concept is not actually removed, the intervention fails

### Failure Mode 2: Poor Reconstruction (Noise)

If we train on specific representations, but during inference we transform different representations:
- Our transformation was optimized for one type of representation
- When applied to a different type, it reconstructs poorly
- **Result**: High noise/errors, degraded model outputs, invalid responses

---

## The Impossible Trade-off: Why Simple Approaches Fail

### Approach 1: Train on Aggregated Representation

- **Training**: Learn to reconstruct an aggregate (e.g., mean/max pooling of the whole sequence)
- **Inference**: We can't transform an "aggregate" in the middle of the model - we have individual tokens
- **Apply to one token?** → Leakage (concept remains in other tokens)
- **Apply to all tokens?** → Poor reconstruction (trained on aggregate, applying to individuals)

### Approach 2: Train on One Specific Position

- **Training**: Learn to reconstruct that one position's representation (e.g., the last token)
- **Inference**: The concept isn't confined to that one position
- **Apply to that position only?** → Leakage (concept exists in other positions)
- **Apply to all positions?** → Poor reconstruction (trained on one type, applying to many different types)

### Approach 3: Train on Random Positions

- **Training**: Learn to reconstruct random positions
- **Problem**: Random positions may not contain the concept
- **Result**: Training data lacks the concept → cannot learn to isolate what isn't there
- **Evidence**: Poor distinguishability scores (F1/MCC barely above random baseline)

### Summary of Approaches: Pros and Cons

| Approach | Trained on | Inference Target | ✓ Pros | ❌ Cons | Viable? |
|----------|------------|------------------|--------|---------|---------|
| **Aggregated** | Full sequence aggregate (mean/max) | All individual tokens | Concept likely in aggregate | Trained on aggregate, applied to individuals → poor reconstruction + high MSE | ❌ No |
| **Single Position** (option 1) | One token position (e.g., last token) | Same single position | Good reconstruction on that position | Concept leaks through other untransformed positions | ❌ No |
| **Single Position** (option 2) | One token position (e.g., last token) | All positions in sequence | No leakage (all tokens transformed) | Trained on one position, applied to all → poor reconstruction on non-trained positions + high MSE | ❌ No |
| **Random Positions** | Random token positions | Same random positions | Memory efficient, good reconstruction if trained on them | Random positions often lack concept → poor distinguishability → can't isolate what isn't there | ❌ No |
---

## The Core Constraints

Any viable solution MUST satisfy BOTH conditions simultaneously:

1. **Complete Concept Removal**: Transform ALL concept-carrying tokens
   - If even one concept-carrying token is left untransformed, information leaks through
   
2. **High-Quality Reconstruction**: Achieve low reconstruction error on ALL transformed tokens
   - If reconstruction error is high, model output degrades (noise/invalid responses)
   - This invalidates the experiment (can't distinguish concept removal from general degradation)

**The fundamental problem**: These two constraints are in tension with simple approaches.

---

## The Suggested Solution: Selective Token Transformation

### The Core Insight: Selective Consistency

The solution requires **training-inference consistency on the concept-carrying subset**.

### The Principle

**Train on exactly the representations that carry the concept, and transform exactly those same representations during inference.**

Not fixed positions. Not aggregates. Not random samples.

**The concept-carrying representations** - wherever they are in each individual sentence.

---

## How It Works

### Phase 1: Identification (Per-Sentence)

For each sentence, **identify which tokens carry the concept**.

- This varies per sentence (different positions, different numbers of tokens)
- Identification method must be consistent between training and inference
- Examples: attention-based, gradient-based, learned importance scoring

### Phase 2: Training (Layer-Level)

1. **Extract** representations from identified concept-carrying tokens across all training sentences
2. **Train** the adversarial autoencoder on this dataset
   - These tokens contain the concept → good distinguishability (high F1/MCC)
   - Enables successful concept isolation into annotation dimension

### Phase 3: Transformation (Model-Level Inference)

For each test sentence during inference:

1. **Identify** concept-carrying tokens (using the same method as training)
2. **Transform** only those identified tokens through the trained encoder-decoder
3. **Leave** non-concept tokens unchanged (pass through without transformation)

---

## Why This Solves Both Constraints

### ✓ Constraint 1: Complete Concept Removal (No Leakage)

- We transform ALL concept-carrying tokens in each sentence
- No path for concept information to flow through
- Zeroing the annotation dimension removes the concept completely

### ✓ Constraint 2: High-Quality Reconstruction (Low Noise)

- We train on concept-carrying tokens
- We apply transformation to concept-carrying tokens
- **Training-inference consistency** → low reconstruction error
- The transformation reconstructs exactly what it learned to reconstruct

### ✓ Additional Benefit: Minimal Degradation

- Non-concept tokens are left unchanged
- No unnecessary noise introduced to irrelevant representations
- Model output quality preserved where concept is not involved

---

## The Key Difference From Prior Approaches

| Aspect | Fixed Approaches | Selective Approach |
|--------|------------------|-------------------|
| **What to transform?** | All tokens or specific position(s) | Concept-carrying tokens (varies per sentence) |
| **Training data** | Fixed extraction method | Only concept-relevant representations |
| **Distinguishability** | May lack concept signal | High (concept is present in training data) |
| **Leakage risk** | High (miss some tokens) or N/A (transform all) | Low (all concept tokens transformed) |
| **Reconstruction quality** | Poor (training-inference mismatch) | Good (training-inference consistency) |
| **Unnecessary noise** | High (transform non-relevant tokens) | Low (only transform what matters) |

---

## Implementation Requirements

To implement this approach, we need:

1. **Token Importance Scoring Method**: A mechanism to identify which tokens carry the concept
   - Must be consistent between training and inference
   - Examples: attention weights, gradient-based attribution, learned scoring network
   
2. **Selective Extraction**: Data preparation that extracts only identified tokens for training

3. **Selective Application**: Model wrapper that applies transformation only to identified tokens during inference

---

## Expected Outcomes

With successful implementation:

1. **Layer-level validation**: 
   - High distinguishability (F1/MCC) on training data
   - Successful adversarial autoencoder training
   - Clear concept isolation in annotation dimension

2. **Model-level validation**:
   - Complete concept removal when annotation dimension is zeroed
   - Low reconstruction error (only transforming what we trained on)
   - Valid model outputs maintained
   - Dramatic performance drop on concept task vs. mild drop from random noise (proves isolation)

---

## Conclusion

The essence of this approach is **selective transformation with training-inference consistency**.

We cannot:
- Train on everything and apply to part of it (leakage)
- Train on part and apply to everything (poor reconstruction)
- Train on the wrong part (no concept to isolate)

We must:
- **Identify the concept-carrying subset** (varies per sentence)
- **Train only on that subset** (concept is present, good distinguishability)
- **Transform only that subset during inference** (consistency → low reconstruction error)
- **Transform all of that subset** (completeness → no leakage)

The solution isn't about a specific pooling method or fixed position. It's about **identifying and consistently operating on the representations that matter for the concept**, wherever they may be in each individual sentence.

