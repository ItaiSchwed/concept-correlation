import torch
from torch import nn


class InverseRMSNorm(nn.Module):
    """
    Inverse Root Mean Square Layer Normalization.
    Undoes RMSNorm by multiplying by the original RMS values.
    """

    def __init__(self):
        """Initialize InverseRMSNorm."""
        super().__init__()

    def forward(self, x: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
        """
        Apply inverse RMSNorm to input tensor.
        
        Args:
            x: Normalized input tensor of shape (..., hidden_dim)
            rms: RMS values from the forward normalization
            
        Returns:
            Denormalized tensor of same shape
        """
        # Denormalize by multiplying by RMS
        denormalized = x * rms
        
        return denormalized

