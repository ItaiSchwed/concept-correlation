"""
Attention-Based Classifier Module
==================================

A neural classifier that uses multi-head self-attention followed by a feed-forward network.
Instead of simple linear classification, this module allows tokens to interact through attention
before making a prediction based on the last token's attended representation.
"""

import torch
from torch import nn


class AttentionClassifier(nn.Module):
    """
    Sentence classifier using attention mechanism followed by feed-forward on last token.
    
    Architecture:
    1. Multi-head self-attention over all tokens in the sequence
    2. Extract the last token's attended representation
    3. Apply feed-forward network for classification
    
    This allows the model to capture inter-token relationships and contextual information
    before making a classification decision.
    """
    
    def __init__(self, input_dim=2048, hidden_dim=256, num_heads=8):
        """
        Initialize the AttentionClassifier.
        
        Args:
            input_dim (int): Dimensionality of input token representations (default: 2048)
            hidden_dim (int): Hidden dimension for feed-forward layer (default: 256)
            num_heads (int): Number of attention heads (default: 8)
        """
        super(AttentionClassifier, self).__init__()
        
        # Multi-head self-attention layer
        self.attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            batch_first=False  # Expects (seq_len, batch, features)
        )
        
        # Feed-forward network for classification (applied to last token)
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization for stable training"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    module.bias.data.fill_(0.01)
    
    def forward(self, sentence_tokens):
        """
        Forward pass through attention and feed-forward layers.
        
        Args:
            sentence_tokens (torch.Tensor): (num_tokens, input_dim) tensor of token representations
        
        Returns:
            torch.Tensor: Scalar prediction for the sentence
        """
        # Reshape for attention: (seq_len, batch=1, features)
        tokens = sentence_tokens.unsqueeze(1)  # (num_tokens, 1, input_dim)
        
        # Apply multi-head self-attention
        # attended: (seq_len, batch=1, embed_dim)
        attended, _ = self.attention(tokens, tokens, tokens)
        
        # Extract last token's representation after attention
        last_token = attended[-1, 0, :]  # (input_dim,)
        
        # Apply feed-forward classifier to last token
        output = self.classifier(last_token)  # (1,)
        
        return output.squeeze()  # Return scalar prediction


