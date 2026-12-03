# Training Paradigms for Binary Classification

This project uses two fundamentally different training paradigms for different use cases. Understanding when to use each is crucial for correct implementation.

## 1. Token-Level Classifier (`token_classifier_trainer.py`)

### Training Paradigm: **Standard Supervised Learning**

Each sample (token/vector) is treated as an independent entity with its own label.

### Architecture Flow:
```
Sample 1 (2048-dim vector) → Classifier → Prediction 1 → Loss₁
Sample 2 (2048-dim vector) → Classifier → Prediction 2 → Loss₂
Sample 3 (2048-dim vector) → Classifier → Prediction 3 → Loss₃
...all samples are independent...

Total Loss = Average(Loss₁, Loss₂, Loss₃, ...)
```

### Key Characteristics:
- ✅ **Fixed-size inputs**: All samples have same dimensions (e.g., 2048)
- ✅ **Independent samples**: Each sample processed independently  
- ✅ **Direct supervision**: Each sample has its own ground truth label
- ✅ **Efficient batching**: Samples grouped into batches for speed
- ✅ **Simple gradient flow**: Loss → Prediction → Sample features

### Use Cases:
1. **Importance Classifier**: Classify individual tokens as informative/not-informative
2. **Distinguishability Classifier**: Test if tokens contain class information
3. **Aggregated Classifier**: Classify pre-aggregated sentence representations (mean pooling)
4. Any task where each fixed-size vector has its own label

### Example:
```python
from trainers.token_classifier_trainer import train_token_classifier
from modules.structs import Datasets, DatasetData

# Each row is one independent sample
train_X = torch.randn(1000, 2048)  # 1000 tokens
train_y = torch.randint(0, 2, (1000,)).bool()  # Binary labels

datasets = Datasets(
    train=DatasetData(X=train_X, y=train_y),
    eval=DatasetData(X=eval_X, y=eval_y),
    test=DatasetData(X=test_X, y=test_y)
)

classifier = train_token_classifier(datasets, num_epochs=40)
```

## 2. Sentence-Level Classifier (`sentence_classifier_trainer.py`)

### Training Paradigm: **Multiple Instance Learning (MIL) with Max Pooling**

Each "bag" (sentence) contains multiple "instances" (tokens), but only the bag has a label. The classifier learns to identify the most discriminative instance in each bag.

### Architecture Flow:
```
Sentence (bag of tokens):
  Token 1 (2048-dim) ──┐
  Token 2 (2048-dim) ──┤
  Token 3 (2048-dim) ──┼─→ Classifier → [score₁, score₂, score₃, ...] 
  Token 4 (2048-dim) ──┤                           ↓
  ...                 ─┘                      MAX POOLING
                                                   ↓
                                              Loss (sentence)
```

### Gradient Flow:
```
Loss → max_score → THE TOKEN WITH MAX SCORE → that token's features
```

**Critical**: Only the token with the maximum score receives strong gradients!

### Key Characteristics:
- ✅ **Variable-length inputs**: Each sentence has different number of tokens
- ✅ **Bag-level labels**: Only sentences have labels, not individual tokens
- ✅ **Max pooling in computational graph**: Part of forward pass, enables gradient flow
- ✅ **Sparse gradients**: Only most discriminative token gets strong gradients
- ❌ **No batching across sentences**: Each sentence processed separately (variable length)

### Why This Works:
- Classifier learns to assign high scores to tokens indicating sentence class
- Max pooling naturally selects the most discriminative token
- Gradient flows through max operation to the selected token
- Over time, classifier learns which token patterns are most informative

### Use Cases:
1. **Sentence Classification**: Classify sentences based on token analysis
2. **Gradient-Based Token Labeling**: Identify which tokens are most important
3. Any task requiring instance-level analysis with bag-level supervision

### Example:
```python
from trainers.sentence_classifier_trainer import train_sentence_classifier

# Sentences are variable length
classifier = train_sentence_classifier(
    train_sentences=train_sentences_df,  # DataFrame with sentence metadata
    eval_sentences=eval_sentences_df,
    hidden_states_all=hidden_states_array,  # Memmap of all token vectors
    num_epochs=50
)

# At inference:
token_scores = classifier(sentence_tokens)  # (num_tokens, 1)
sentence_pred = token_scores.max()  # Max pooling for sentence prediction
```

## Critical Differences

### Data Preparation

**Token-Level:**
```python
# Pre-load all tokens into fixed-size tensor
train_X = torch.stack([token1, token2, token3, ...])  # (N, 2048)
train_y = torch.tensor([label1, label2, label3, ...])  # (N,)
```

**Sentence-Level:**
```python
# No pre-loading - load tokens on-the-fly during training
for sentence in sentences:
    tokens = load_tokens(sentence)  # Variable length!
    # Process immediately, no batching
```

### Loss Computation

**Token-Level:**
```python
predictions = classifier(batch_tokens)  # (batch_size, 1)
loss = criterion(predictions, batch_labels)  # One loss per token
```

**Sentence-Level:**
```python
token_scores = classifier(sentence_tokens)  # (num_tokens, 1)
sentence_pred = token_scores.max()  # Max pooling
loss = criterion(sentence_pred, sentence_label)  # One loss per sentence
```

### Gradient Behavior

**Token-Level:**
- All tokens in batch receive gradients
- Gradient magnitude proportional to prediction error
- Each token updated independently

**Sentence-Level:**
- Only the max-scoring token receives strong gradient
- Other tokens receive weak/no gradients
- Enforces sparsity: learn to identify "the most important" token

## Why These Are NOT Interchangeable

### ❌ Wrong: Using Token-Level Trainer for Sentence Classification

```python
# This treats each token independently
for token in sentence_tokens:
    pred = classifier(token)
    loss = criterion(pred, sentence_label)  # All tokens get same loss!
```

**Problem**: All tokens receive equal gradient signal regardless of importance. Doesn't learn which tokens are discriminative.

### ❌ Wrong: Pre-Aggregating Before Training

```python
# This removes max pooling from computational graph
sentence_repr = sentence_tokens.max(dim=0)[0]  # Aggregate first
pred = classifier(sentence_repr)  # Then classify
```

**Problem**: Max pooling happens outside computational graph. Can't identify which tokens are important. Breaks gradient-based token labeling.

### ✅ Correct: Max Pooling in Computational Graph

```python
# Max pooling is part of forward pass
token_scores = classifier(sentence_tokens)  # Score each token
sentence_pred = token_scores.max()  # Max pooling WITH gradients
loss.backward()  # Gradients flow through max operation
```

**Result**: Gradients reveal which token was most important for prediction.

## When to Use Which Paradigm

### Use Token-Level Classifier When:
- Each sample has its own label
- All samples are fixed size
- Want to classify independent vectors
- Need efficient batch processing
- Examples: token importance, distinguishability testing

### Use Sentence-Level Classifier When:
- Samples are variable-length sequences
- Only sequence-level labels available
- Need to identify most discriminative elements
- Want sparse, interpretable gradients
- Examples: sentence classification, gradient-based token analysis

## Summary

These are **fundamentally different learning paradigms**, not just different ways to prepare data. Choosing the wrong one will result in poor performance or incorrect behavior (like labeling all tokens as not informative).

Always consider:
1. What are you classifying? (individual vectors vs sequences)
2. Where are the labels? (per-sample vs per-sequence)
3. Do you need gradient-based analysis? (requires MIL with max pooling)
4. Are inputs fixed-size or variable-length?

The answer to these questions determines which trainer to use.

