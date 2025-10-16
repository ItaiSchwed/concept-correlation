import torch
import numpy as np
from torch import nn
from torch.nn import MSELoss
from abc import ABC, abstractmethod
from typing import Dict, Optional

from modules.inverse_standard_scaler import InverseStandardScaler
from modules.linear_classifier import LinearClassifier
from modules.standard_scaler import StandardScaler
from modules.structs import ScalerMetadata


class BaseTransformation(nn.Module, ABC):
    """
    Abstract base class for layer output transformations.
    Each transformation should implement how to modify hidden states.
    """
    
    def __init__(self):
        super().__init__()
        # Use sum reduction for easier accumulation across batches
        self.mse_loss = MSELoss(reduction='sum')
    
    @abstractmethod
    def transform(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Transform the hidden states.
        
        Args:
            hidden_states: Input hidden states tensor
            
        Returns:
            Transformed hidden states tensor
        """
        raise NotImplementedError()
    
    def reset_metrics(self):
        """Reset internal metrics."""
        self.mse = 0
        self.examples_count = 1e-10  # not zero for numerical stability
    
    def get_metrics(self) -> Dict[str, float]:
        """Get transformation metrics."""
        return {'mse': self.mse / self.examples_count}


class AETransformation(BaseTransformation):
    """
    Autoencoder-based transformation that encodes, modifies latent space, and decodes.
    """
    
    def __init__(self,
                 encoder: LinearClassifier,
                 decoder: LinearClassifier,
                 scaler_metadata: Optional[ScalerMetadata] = None,
                 dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        
        self.dtype = dtype
        
        # Encoder & Decoder
        self.encoder = encoder.to(self.dtype)
        self.decoder = decoder.to(self.dtype)
        
        # Optional scaling
        self.scaler_metadata = scaler_metadata
        if scaler_metadata is not None:
            self.scaler = StandardScaler(scaler_metadata.mean, scaler_metadata.std).to(self.dtype)
            self.inverse_scaler = InverseStandardScaler(scaler_metadata.mean, scaler_metadata.std).to(self.dtype)
            self.scaled_mse = 0
        else:
            self.scaler = None
            self.inverse_scaler = None
    
    def _validate_dimensions(self, hidden_size: int):
        """Validate encoder/decoder dimensions against hidden_states size."""
        # 1. Encoder input size should equal hidden_states size
        if self.encoder.fc.in_features != hidden_size:
            raise ValueError(
                f"Encoder input_dim ({self.encoder.fc.in_features}) must match "
                f"hidden_states size ({hidden_size})"
            )
        
        # 2. Encoder output size should equal decoder input size
        if self.decoder.fc.in_features != self.encoder.fc.out_features:
            raise ValueError(
                f"Decoder input_dim ({self.decoder.fc.in_features}) must match "
                f"Encoder output_dim ({self.encoder.fc.out_features})"
            )
        
        # 3. Decoder output size should equal hidden_states size
        if self.decoder.fc.out_features != hidden_size:
            raise ValueError(
                f"Decoder output_dim ({self.decoder.fc.out_features}) must match "
                f"hidden_states size ({hidden_size})"
            )
    
    def transform(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply AE transformation: scale -> encode -> modify latent -> decode -> inverse scale.
        """
        # Validate dimensions against actual hidden_states
        hidden_size = hidden_states.shape[-1]
        self._validate_dimensions(hidden_size)
        
        # Store original for metrics
        original_hidden_states = hidden_states.detach()
        
        # Scale if enabled
        if self.scaler is not None:
            scaled_hidden_states = self.scaler(hidden_states)
        else:
            scaled_hidden_states = hidden_states
        
        # Encode
        latent = self.encoder(scaled_hidden_states)
        
        # Zero the last latent dimension
        latent[..., -1] = 0
        
        # Decode
        reconstructed = self.decoder(latent)
        
        # Inverse scale if enabled
        if self.inverse_scaler is not None:
            scaled_reconstructed = reconstructed
            reconstructed = self.inverse_scaler(reconstructed)
            
            # Compute scaled MSE without affecting gradients
            with torch.no_grad():
                # MSE with reduction='sum' gives sum of squared errors
                # This properly weights batches of different sizes
                self.scaled_mse += self.mse_loss(scaled_reconstructed, scaled_hidden_states).item()
        
        # Compute MSE without affecting gradients
        with torch.no_grad():
            # MSE with reduction='sum' gives sum of squared errors
            # This properly weights batches of different sizes
            self.mse += self.mse_loss(reconstructed, original_hidden_states).item()
        
        self.examples_count += reconstructed.numel()
        
        return reconstructed
    
    def reset_metrics(self):
        """Reset AE-specific metrics."""
        super().reset_metrics()
        if self.scaler is not None:
            self.scaled_mse = 0
    
    def get_metrics(self) -> Dict[str, float]:
        """Get AE-specific metrics."""
        metrics = super().get_metrics()
        if self.scaler is not None:
            metrics['scaled_mse'] = self.scaled_mse / self.examples_count
        return metrics


class RandomNoiseTransformation(BaseTransformation):
    """
    Random noise transformation that adds Gaussian noise to hidden states.
    """
    
    def __init__(self, target_mse: float):
        super().__init__()
        self.noise_std = np.sqrt(target_mse)
    
    def transform(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Add random Gaussian noise to hidden states.
        """
        noise = torch.randn_like(hidden_states) * self.noise_std
        new_hidden_states = hidden_states + noise
        
        # Compute MSE without affecting gradients
        with torch.no_grad():
            # MSE with reduction='sum' gives sum of squared errors
            # This properly weights batches of different sizes
            self.mse += self.mse_loss(new_hidden_states, hidden_states).item()
        
        self.examples_count += new_hidden_states.numel()
        
        return new_hidden_states
