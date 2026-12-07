"""
Token-Level Classifier Trainer
================================

TRAINING PARADIGM: Standard Supervised Learning

This trainer implements standard binary classification where each sample is
treated independently. This is the classical supervised learning approach.

Architecture Flow:
-----------------
Sample 1 (fixed-size vector) → Classifier → Prediction 1 → Loss 1
Sample 2 (fixed-size vector) → Classifier → Prediction 2 → Loss 2
Sample 3 (fixed-size vector) → Classifier → Prediction 3 → Loss 3
...all samples are independent...

Total Loss = Average(Loss 1, Loss 2, Loss 3, ...)

Key Characteristics:
-------------------
1. **Fixed-size inputs**: Each sample must have the same dimensions (e.g., 2048)
2. **Independent samples**: Each sample is processed independently
3. **Direct supervision**: Each sample has its own ground truth label
4. **Standard batching**: Samples are grouped into batches for efficient training
5. **Simple gradient flow**: Loss → Prediction → Sample features

Use Cases:
----------
- Token importance classification (each token is classified independently)
- Distinguishability testing (tokens from informative vs non-informative sets)
- Any task where each fixed-size vector gets its own label

Example:
--------
```python
from trainers.token_classifier_trainer import train_token_classifier
from modules.structs import Datasets, DatasetData

# Each row is one independent sample
train_X = torch.randn(1000, 2048, dtype=torch.bfloat16)  # 1000 tokens, each 2048-dim
train_y = torch.randint(0, 2, (1000,)).bool()  # Binary labels

datasets = Datasets(
    train=DatasetData(X=train_X, y=train_y),
    eval=DatasetData(X=eval_X, y=eval_y),
    test=DatasetData(X=test_X, y=test_y)
)

classifier = train_token_classifier(datasets, num_epochs=40)
```

Extracted from layer_level_analysis.ipynb for reuse across multiple notebooks.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, matthews_corrcoef, accuracy_score
from sklearn.decomposition import PCA
from umap import UMAP
from torch.utils.data import TensorDataset, DataLoader

from modules.structs import Datasets
from modules.linear_classifier import LinearClassifier


def calculate_metrics(y_true, y_pred_raw):
    """
    Calculates Accuracy, F1-score, and MCC for given predictions.

    Args:
        y_true: True labels (torch.Tensor)
        y_pred_raw: Raw predictions before applying threshold (torch.Tensor)

    Returns:
        tuple: (accuracy, f1_score, mcc_score)
    """
    # Convert to bool for binary predictions (numpy compatible)
    y_pred_binary = (y_pred_raw > 0).bool()
    y_true_np = y_true.cpu().numpy()
    y_pred_np = y_pred_binary.cpu().numpy()

    acc = accuracy_score(y_true_np, y_pred_np)
    f1 = f1_score(y_true_np, y_pred_np, zero_division=0)
    mcc = matthews_corrcoef(y_true_np, y_pred_np)

    return acc, f1, mcc


def train_token_classifier(datasets: Datasets, learning_rate=1e-3, weight_decay=1e-5,
                           num_epochs=8, batch_size=128, device=None, evaluate_test=True):
    """
    Trains a token-level classifier using standard supervised learning.
    
    Each sample (token) is treated independently with its own label.
    Uses standard batched training for efficiency.
    
    Args:
        datasets: Datasets object containing train, eval, and test DatasetData
        learning_rate: Learning rate for Adam optimizer (default: 1e-3)
        weight_decay: L2 regularization weight (default: 1e-5)
        num_epochs: Number of training epochs (default: 8)
        batch_size: Batch size for training (default: 128)
        device: torch device to use. If None, auto-detects (default: None)
    
    Returns:
        LinearClassifier: Trained classifier with best weights loaded
    """
    # Auto-detect device if not provided
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else
                              ("mps" if torch.backends.mps.is_available() else "cpu"))

    dataloader = DataLoader(dataset=TensorDataset(datasets.train.X, datasets.train.y),
                            batch_size=batch_size, shuffle=True)

    classification_loss_fn = nn.BCEWithLogitsLoss()

    data_dim = datasets.train.X.shape[1]

    # Convert classifier to bfloat16 to match input data dtype and avoid casting overhead
    classifier = LinearClassifier(data_dim, 1).to(device).to(torch.bfloat16)
    best_classifier_state = None
    best_combined_score = -1
    best_epoch = -1

    optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate, weight_decay=weight_decay)

    print(f"\n--- Starting Training of Token Classifier ---")

    for epoch in range(num_epochs):
        classifier.train()
        for batch_idx, (X_batch, y_batch) in enumerate(dataloader):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            classifier.zero_grad()
            pred_raw = classifier(X_batch).squeeze()

            loss = classification_loss_fn(pred_raw, y_batch.to(torch.bfloat16))
            loss.backward()
            optimizer.step()

        # Evaluate on eval set after each epoch
        with torch.no_grad():
            classifier.eval()
            eval_preds_raw = classifier(datasets.eval.X).squeeze()
            eval_loss = classification_loss_fn(eval_preds_raw, datasets.eval.y.to(torch.bfloat16))
            eval_acc, eval_f1, eval_mcc = calculate_metrics(datasets.eval.y, eval_preds_raw)

            print(f"Eval results Epoch [{epoch + 1}/{num_epochs}], "
                  f"Loss: {eval_loss.item():.4f}, Accuracy: {eval_acc:.4f}, F1: {eval_f1:.4f}, MCC: {eval_mcc:.4f}")

            # Track best model based on combined F1 + MCC score
            combined_score = eval_f1 + eval_mcc
            if combined_score > best_combined_score:
                best_combined_score = combined_score
                best_classifier_state = classifier.state_dict()
                best_epoch = epoch + 1

    print(f"--- Token Classifier Training Complete ---\n")

    # Load best model weights
    if best_classifier_state:
        classifier.load_state_dict(best_classifier_state)
        print(f"--- Chosen Classifier from Epoch: {best_epoch} ---")
    else:
        print("--- No best classifier found, using last epoch's classifier ---")

    # Test is evaluated only for final runs; Optuna trials must keep it untouched.
    if evaluate_test:
        with torch.no_grad():
            print("\n--- Token Classifier Test Evaluation ---")
            test_preds_raw = classifier(datasets.test.X).squeeze()
            test_acc, test_f1, test_mcc = calculate_metrics(datasets.test.y, test_preds_raw)

            print(f"Test results, Accuracy: {test_acc:.4f}, F1: {test_f1:.4f}, MCC: {test_mcc:.4f}")

    return classifier


def visualize_token_classifier(X, y, classifier, ax, plot_title="", dimensionality_reduction='PCA'):
    """
    Visualizes token classifier results showing a 1D projection from the classifier with jitter.
    Draws on provided matplotlib axis.

    Args:
        X (torch.Tensor): The input features (fixed-size vectors).
        y (torch.Tensor): The true labels.
        classifier: The classifier object that outputs a 1D array.
        ax (matplotlib.axes.Axes): A single matplotlib axis object to draw on.
        plot_title (str): the plot title.
        dimensionality_reduction (str): Not used anymore, kept for backward compatibility.
    """
    y_np = y.detach().cpu().numpy()

    # Get classifier predictions
    with torch.no_grad():
        classified_X = classifier(X).squeeze().float().cpu().numpy()

    # Add jitter for better visualization
    jitter_amount = 0.05 * (classified_X.max() - classified_X.min())
    jitter = np.random.randn(len(classified_X)) * jitter_amount

    # --- 1D Classifier Output with Jitter Plot ---
    ax.scatter(jitter[y_np], classified_X[y_np], color='darkgreen', label='Positive', alpha=0.7)
    ax.scatter(jitter[~y_np], classified_X[~y_np], color='red', label='Negative', alpha=0.7)

    ax.set_title(plot_title)
    ax.set_ylabel('Classifier Output (1D)')
    ax.set_xlabel('Jitter (for visualization)')
    ax.grid(True)
    ax.legend(title="Classes")

    # --- Adjust y-axis for symmetry and add line at y=0 ---
    max_abs_y = np.max(np.abs(classified_X))
    ax.set_ylim(-max_abs_y * 1.1, max_abs_y * 1.1)  # Add some padding
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
