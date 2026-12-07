"""
Attention-Based Sentence Classifier Trainer
============================================

TRAINING PARADIGM: Attention-Based Sequence Classification

This trainer implements an attention-based approach where tokens in a sentence
can interact through multi-head self-attention before classification is performed
on the last token's attended representation.

Architecture Flow:
-----------------
Sentence (sequence of tokens):
  Token 1 (2048 dims) ──┐
  Token 2 (2048 dims) ──┤
  Token 3 (2048 dims) ──┼─→ Multi-Head Attention ─→ Last Token ─→ Feed-Forward ─→ Loss
  Token 4 (2048 dims) ──┤
  ...                 ──┘

Key Characteristics:
-------------------
1. **Variable-length inputs**: Each sentence has different number of tokens
2. **Bag-level labels**: Only sentences have labels, not individual tokens
3. **Attention mechanism**: Tokens interact and build context-aware representations
4. **Last token prediction**: Classification based on last token after attention
5. **No batching across sentences**: Each sentence processed separately (variable length)

Why This Works:
--------------
- Attention allows tokens to communicate and share information
- The last token aggregates information from all tokens via attention
- Feed-forward network provides additional capacity for classification
- Captures inter-token relationships and contextual patterns

Comparison with Linear MIL:
---------------------------
**Linear MIL**: Max pooling over independent token scores
**Attention-Based**: Last token attends to all tokens, then classified

This is more powerful as it captures relationships between tokens, not just
individual token importance.
"""

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, matthews_corrcoef
import numpy as np

from modules.attention_classifier import AttentionClassifier


def calculate_sentence_metrics(y_true, y_pred):
    """
    Calculates F1-score, MCC, and accuracy for sentence-level predictions.
    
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


def evaluate_attention_classifier(classifier, sentence_data, hidden_states):
    """
    Evaluate attention-based sentence classifier.
    
    Args:
        classifier: Trained AttentionClassifier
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
            
            # Predict using attention-based classifier
            sentence_pred = classifier(sentence_hidden)  # Scalar output
            
            # Convert to int for prediction (0 or 1)
            pred_class = int((sentence_pred > 0).item())
            all_preds.append(pred_class)
            all_labels.append(row['label'])
    
    return calculate_sentence_metrics(all_labels, all_preds)


def train_attention_classifier(train_sentences, eval_sentences, hidden_states_all,
                               learning_rate=1e-3, weight_decay=1e-5, 
                               num_epochs=50, device=None,
                               hidden_dim=256, num_heads=8):
    """
    Trains an attention-based sentence classifier.
    
    The classifier uses multi-head self-attention to allow tokens to interact,
    then classifies based on the last token's attended representation.
    
    Args:
        train_sentences: DataFrame with training sentence metadata
        eval_sentences: DataFrame with evaluation sentence metadata
        hidden_states_all: Torch tensor (bfloat16) or numpy array of token hidden states
        learning_rate: Learning rate for Adam optimizer (default: 1e-3)
        weight_decay: L2 regularization weight (default: 1e-5)
        num_epochs: Number of training epochs (default: 50)
        device: torch device to use. If None, auto-detects (default: None)
        hidden_dim: Hidden dimension for feed-forward layer (default: 256)
        num_heads: Number of attention heads (default: 8)
    
    Returns:
        AttentionClassifier: Trained classifier with best weights loaded
    """
    # Auto-detect device if not provided
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else
                            ("mps" if torch.backends.mps.is_available() else "cpu"))
    
    # Assume hidden states have dimensionality 2048 (standard for many transformers)
    input_dim = 2048
    
    classifier = AttentionClassifier(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_heads=num_heads
    ).to(device)
    
    optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    
    best_eval_score = 0
    best_model_state = None
    best_epoch = 0
    
    print("="*60)
    print("Training Attention-Based Sentence Classifier")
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
            
            # Forward pass: attention + feed-forward on last token
            sentence_pred = classifier(sentence_hidden)  # Scalar output
            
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
            eval_metrics = evaluate_attention_classifier(classifier, eval_sentences, hidden_states_all)
            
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
    final_metrics = evaluate_attention_classifier(classifier, eval_sentences, hidden_states_all)
    print("\n" + "="*60)
    print("Final Evaluation Metrics")
    print("="*60)
    print(f"Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"F1 Score: {final_metrics['f1']:.4f}")
    print(f"MCC:      {final_metrics['mcc']:.4f}")
    print("="*60)
    
    return classifier


