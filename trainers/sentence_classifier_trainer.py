"""
Sentence-Level Classifier Trainer
==================================

TRAINING PARADIGM: Multiple Instance Learning (MIL) with Max Pooling

This trainer implements Multiple Instance Learning where each "bag" (sentence)
contains multiple "instances" (tokens), but only the bag has a label. The
classifier learns to identify discriminative instances within each bag.

Architecture Flow:
-----------------
Sentence (bag of tokens):
  Token 1 (2048 dims) ──┐
  Token 2 (2048 dims) ──┤
  Token 3 (2048 dims) ──┼─→ Classifier → [score₁, score₂, score₃, ...] → MAX → Loss
  Token 4 (2048 dims) ──┤
  ...                 ──┘

Gradient Flow:
  Loss → max_score → THE TOKEN WITH MAX SCORE → that token's features

Key Characteristics:
-------------------
1. **Variable-length inputs**: Each sentence has different number of tokens
2. **Bag-level labels**: Only sentences have labels, not individual tokens
3. **Max pooling in computation graph**: Part of the forward pass, not preprocessing
4. **Sparse gradients**: Only the "most discriminative" token gets strong gradients
5. **No batching across sentences**: Each sentence processed separately (variable length)

Why This Works:
--------------
- The classifier learns to assign high scores to tokens that indicate sentence class
- Max pooling naturally selects the most discriminative token
- Gradient flows through the max operation to the selected token
- Over time, classifier learns which token patterns are most informative

Use Cases:
----------
- Sentence classification via token analysis
- Identifying discriminative tokens for gradient-based importance labeling
- Any task requiring instance-level analysis with bag-level supervision

Example:
--------
```python
from trainers.sentence_classifier_trainer import train_sentence_classifier

# Function to load variable-length token sequences for each sentence
def load_sentence_tokens(sentence_data, hidden_states):
    for _, row in sentence_data.iterrows():
        token_ids = range(row['start_token_id'], row['end_token_id'])
        # Handle both torch tensors (preferred) and numpy arrays (legacy)
        if isinstance(hidden_states, torch.Tensor):
            tokens = hidden_states[token_ids].to(torch.bfloat16)
        else:
            tokens = torch.from_numpy(hidden_states[token_ids].astype(np.float32)).to(torch.bfloat16)
        yield tokens, row['label']

classifier = train_sentence_classifier(
    train_sentences=train_sentences,
    eval_sentences=eval_sentences,
    hidden_states_all=hidden_states_array,
    num_epochs=50
)

# At inference:
token_scores = classifier(sentence_tokens)  # (num_tokens, 1)
sentence_pred = token_scores.max()  # Max pooling
```

Comparison with Token-Level Training:
------------------------------------
**Token-Level**: Each token is independent, all get gradients
**Sentence-Level (MIL)**: Tokens are grouped, only max token gets gradient

This is NOT equivalent to training on individual tokens with sentence labels!
The max pooling MUST be in the computational graph for gradient-based analysis.
"""

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, matthews_corrcoef
import numpy as np

from modules.linear_classifier import LinearClassifier


def calculate_sentence_metrics(y_true, y_pred):
    """
    Calculates F1-score and MCC for sentence-level predictions.
    
    Args:
        y_true: True labels (list or numpy array)
        y_pred: Predicted labels (list or numpy array)
    
    Returns:
        dict: Dictionary with 'f1', 'mcc', and 'accuracy' scores
    """
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    accuracy = np.mean(np.array(y_pred) == np.array(y_true))
    return {'f1': f1, 'mcc': mcc, 'accuracy': accuracy}


def evaluate_sentence_classifier(classifier, sentence_data, hidden_states):
    """
    Evaluate sentence classifier using max pooling over token predictions.
    
    Args:
        classifier: Trained LinearClassifier
        sentence_data: DataFrame with sentence metadata (start_token_id, end_token_id, label)
        hidden_states: Torch tensor (bfloat16) or numpy array of token hidden states
    
    Returns:
        dict: Dictionary with 'f1', 'mcc', and 'accuracy' scores
    """
    classifier.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for _, row in sentence_data.iterrows():
            # Load sentence tokens
            token_ids = range(row['start_token_id'], row['end_token_id'])
            # Handle both torch tensors (preferred) and numpy arrays (legacy)
            if isinstance(hidden_states, torch.Tensor):
                sentence_hidden = hidden_states[token_ids].to(torch.bfloat16)
            else:
                sentence_hidden = torch.from_numpy(
                    hidden_states[token_ids].astype(np.float32)
                ).to(torch.bfloat16)
            
            # Move to same device as classifier
            device = next(classifier.parameters()).device
            sentence_hidden = sentence_hidden.to(device)
            
            # Predict: classify each token, use max pooling for sentence prediction
            token_scores = classifier(sentence_hidden)  # (num_tokens, 1)
            sentence_pred = token_scores.squeeze().max()  # Max score across all tokens (scalar)
            
            # Convert to int for prediction (0 or 1)
            pred_class = int((sentence_pred > 0).item())
            all_preds.append(pred_class)
            all_labels.append(row['label'])
    
    return calculate_sentence_metrics(all_labels, all_preds)


def train_sentence_classifier(train_sentences, eval_sentences, hidden_states_all,
                              learning_rate=1e-3, weight_decay=1e-5, 
                              num_epochs=50, device=None):
    """
    Trains a sentence classifier using Multiple Instance Learning with max pooling.
    
    IMPORTANT: The max pooling is part of the computational graph, not preprocessing!
    This allows gradients to flow back through the max operation to identify which
    tokens are most discriminative.
    
    Args:
        train_sentences: DataFrame with training sentence metadata
        eval_sentences: DataFrame with evaluation sentence metadata
        hidden_states_all: Torch tensor (bfloat16) or numpy array of token hidden states
        learning_rate: Learning rate for Adam optimizer (default: 1e-3)
        weight_decay: L2 regularization weight (default: 1e-5)
        num_epochs: Number of training epochs (default: 50)
        device: torch device to use. If None, auto-detects (default: None)
    
    Returns:
        LinearClassifier: Trained classifier with best weights loaded
    """
    # Auto-detect device if not provided
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else
                            ("mps" if torch.backends.mps.is_available() else "cpu"))
    
    # Assume hidden states have dimensionality 2048 (can be inferred from data)
    input_dim = 2048  # Standard for many transformers
    
    classifier = LinearClassifier(input_dim, 1).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    
    best_eval_score = 0
    best_model_state = None
    best_epoch = 0
    
    print("="*60)
    print("Training Sentence-Level Classifier (MIL with Max Pooling)")
    print("="*60)
    
    for epoch in range(num_epochs):
        classifier.train()
        train_loss = 0
        
        # Training loop - process one sentence at a time (variable length)
        for _, row in train_sentences.iterrows():
            # Load sentence tokens
            token_ids = range(row['start_token_id'], row['end_token_id'])
            # Handle both torch tensors (preferred) and numpy arrays (legacy)
            if isinstance(hidden_states_all, torch.Tensor):
                sentence_hidden = hidden_states_all[token_ids].to(torch.bfloat16).to(device)
            else:
                sentence_hidden = torch.from_numpy(
                    hidden_states_all[token_ids].astype(np.float32)
                ).to(torch.bfloat16).to(device)
            
            # Forward pass: classify each token, use max pooling for sentence prediction
            token_scores = classifier(sentence_hidden)  # (num_tokens, 1)
            sentence_pred = token_scores.squeeze().max()  # Max score (scalar)
            
            # Compute loss
            label = torch.tensor(row['label'], dtype=torch.bfloat16).to(device)
            loss = criterion(sentence_pred, label)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Evaluation every 5 epochs
        if (epoch + 1) % 5 == 0:
            eval_metrics = evaluate_sentence_classifier(classifier, eval_sentences, hidden_states_all)
            
            print(f"Epoch [{epoch + 1:2d}/{num_epochs}] | "
                  f"Train Loss: {train_loss / len(train_sentences):.4f} | "
                  f"Eval Acc: {eval_metrics['accuracy']:.4f}, "
                  f"F1: {eval_metrics['f1']:.4f}, MCC: {eval_metrics['mcc']:.4f}")
            
            # Save best model based on F1 + MCC
            eval_score = eval_metrics['f1'] + eval_metrics['mcc']
            if eval_score > best_eval_score:
                best_eval_score = eval_score
                best_model_state = classifier.state_dict().copy()
                best_epoch = epoch + 1
                print(f"  ✓ New best model! (F1+MCC = {eval_score:.4f})")
    
    # Load best model
    if best_model_state is not None:
        classifier.load_state_dict(best_model_state)
        print(f"\n✓ Loaded best model from epoch {best_epoch} with score: {best_eval_score:.4f}")
    
    # Final evaluation
    final_metrics = evaluate_sentence_classifier(classifier, eval_sentences, hidden_states_all)
    print("\n" + "="*60)
    print("Final Evaluation Metrics")
    print("="*60)
    print(f"Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"F1 Score: {final_metrics['f1']:.4f}")
    print(f"MCC:      {final_metrics['mcc']:.4f}")
    print("="*60)
    
    return classifier

