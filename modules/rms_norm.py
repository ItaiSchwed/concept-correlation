import torch
from torch import nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Normalizes the input tensor along the last dimension using RMS.
    """

    def __init__(self, eps: float = 1e-6):
        """
        Initialize RMSNorm.
        
        Args:
            eps: Small epsilon for numerical stability
        """
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMSNorm to input tensor.
        
        Args:
            x: Input tensor of shape (..., hidden_dim)
            
        Returns:
            Normalized tensor of same shape, RMS values for inverse operation
        """
        # Calculate RMS along last dimension
        # RMS = sqrt(mean(x^2))
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        
        # Normalize by RMS
        normalized = x / rms
        
        return normalized, rms

