import torch
import numpy as np
from torch import nn
from torch.nn import MSELoss
from abc import ABC, abstractmethod
from typing import Dict, Optional

from modules.inverse_standard_scaler import InverseStandardScaler
from modules.linear_classifier import LinearClassifier
from modules.standard_scaler import StandardScaler
from modules.rms_norm import RMSNorm
from modules.inverse_rms_norm import InverseRMSNorm
from modules.structs import ScalerMetadata, LatentDimBounds, TransformationMetadata


class BaseTransformation(nn.Module, ABC):
    """
    Abstract base class for layer output transformations.
    Each transformation should implement how to modify hidden states.
    """

    def __init__(self):
        super().__init__()
        # Use sum reduction for easier accumulation across batches
        self.mse_loss = MSELoss(reduction='sum')
        # Initialize metrics directly (can't call reset_metrics() here due to inheritance)
        self.mse = 0
        self.examples_count = 1e-10  # not zero for numerical stability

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
                 transformation_metadata: Optional[TransformationMetadata] = None,
                 latent_dim_bounds: Optional['LatentDimBounds'] = None,
                 dtype: torch.dtype = torch.bfloat16,
                 intervention_mode: Optional[str] = None):
        super().__init__()

        self.dtype = dtype

        # Encoder & Decoder - convert to bfloat16 and set to eval mode
        self.encoder = encoder.to(self.dtype).eval()
        self.decoder = decoder.to(self.dtype).eval()

        # Store transformation metadata
        self.transformation_metadata = transformation_metadata
        
        # Setup transformation-specific components based on type
        if transformation_metadata is not None:
            transformation_type = transformation_metadata.type
            
            # Validate transformation type
            if transformation_type not in ['scale', 'norm']:
                raise ValueError(
                    f"transformation_metadata.type must be 'scale' or 'norm', got {transformation_type}")
            
            if transformation_type == 'scale':
                # Scaling transformation requires fitted data (ScalerMetadata)
                if transformation_metadata.data is None:
                    raise ValueError("transformation_metadata.data (ScalerMetadata) required when type='scale'")
                self.scaler = StandardScaler(transformation_metadata.data.mean, transformation_metadata.data.std)
                self.inverse_scaler = InverseStandardScaler(transformation_metadata.data.mean, transformation_metadata.data.std)
                self.transformed_mse = 0
            elif transformation_type == 'norm':
                # RMSNorm doesn't require fitted metadata - computed on-the-fly
                self.rms_norm = RMSNorm()
                self.inverse_rms_norm = InverseRMSNorm()
                self.transformed_mse = 0

        # Store percentile bounds calculated during training (1% and 99%)
        self.latent_dim_bounds = latent_dim_bounds

        # Intervention mode: None, 'negative', 'neutral', or 'positive'
        if intervention_mode not in [None, 'negative', 'neutral', 'positive']:
            raise ValueError(
                f"intervention_mode must be None, 'negative', 'neutral', or 'positive', got {intervention_mode}")
        self.intervention_mode = intervention_mode

        # Track last dimension values for scoring each example
        self.last_dim_values = []
        
        # Store current attention_mask for hook access (set before each forward pass)
        self.current_attention_mask = None
        
        # Flag to control whether to apply transformation during generation steps
        # If True, only transform input tokens (not generated tokens)
        # This is useful because transformed input states are cached in past_key_values
        # and will affect generation even without transforming new tokens
        self.apply_only_to_input = False
        self._is_generation_step = False
        
    def set_attention_mask(self, attention_mask: Optional[torch.Tensor]):
        """Set the current attention_mask for use in transform during forward pass."""
        self.current_attention_mask = attention_mask
        
    def set_apply_only_to_input(self, apply_only: bool):
        """Set whether to apply transformation only to input tokens (not during generation)."""
        self.apply_only_to_input = apply_only
        
    def set_is_generation_step(self, is_generation: bool):
        """Mark whether current forward pass is a generation step."""
        self._is_generation_step = is_generation
        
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

    def transform(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Apply AE transformation ONLY to the last token: transform -> encode -> modify latent -> decode -> inverse transform.
        Also tracks last dimension values for scoring each example.
        All other tokens are left unchanged.
        
        Args:
            hidden_states: Shape (batch_size, seq_length, hidden_dim)
            attention_mask: Optional, shape (batch_size, seq_length). 1 for real tokens, 0 for padding.
                           Used to find the actual last non-padding token position.
        """
        # If apply_only_to_input is True and this is a generation step, skip transformation
        if self.apply_only_to_input and getattr(self, '_is_generation_step', False):
            return hidden_states
        
        # Validate dimensions against actual hidden_states
        hidden_size = hidden_states.shape[-1]
        self._validate_dimensions(hidden_size)

        batch_size, seq_length, _ = hidden_states.shape
        
        # Use stored attention_mask if not provided (for hook access)
        if attention_mask is None:
            attention_mask = self.current_attention_mask
        
        # Find the actual last token position (not padding) for each sequence
        if attention_mask is not None and seq_length > 1:
            # Use attention mask to find actual last token positions
            # attention_mask shape: (batch_size, seq_length), 1 for real tokens, 0 for padding
            # Sum along seq_length gives the number of real tokens per sequence
            seq_lengths = attention_mask.sum(dim=1).long()  # (batch_size,)
            last_token_indices = seq_lengths - 1  # Convert to 0-indexed positions
            
            # Gather the actual last tokens for each sequence
            # Use advanced indexing: for each batch item i, get position last_token_indices[i]
            batch_indices = torch.arange(batch_size, device=hidden_states.device)
            last_token = hidden_states[batch_indices, last_token_indices, :].unsqueeze(1)  # (batch_size, 1, hidden_dim)
            using_attention_mask = True
        else:
            # Fallback: use position -1 (works for single-token generation or when no mask provided)
            # Shape: (batch_size, seq_length, hidden_dim) -> (batch_size, 1, hidden_dim)
            last_token = hidden_states[:, -1:, :]
            last_token_indices = None
            using_attention_mask = False
        # Keep original for MSE computation - ensure it's in bfloat16 to match processing
        original_last_token = last_token.detach().to(self.dtype)  # Ensure bfloat16
        # Use same tensor for processing (already in correct dtype)
        last_token_ae_dtype = original_last_token

        # Apply transformation if enabled (only last token) - operates in bfloat16
        rms_values = None  # Store RMS values for inverse norm
        if self.transformation_metadata is not None:
            if self.transformation_metadata.type == 'scale':
                transformed_last_token = self.scaler(last_token_ae_dtype)
            elif self.transformation_metadata.type == 'norm':
                # RMSNorm returns both normalized tensor and RMS values
                transformed_last_token, rms_values = self.rms_norm(last_token_ae_dtype)
        else:
            transformed_last_token = last_token_ae_dtype

        # Encode (only last token)
        latent = self.encoder(transformed_last_token)

        # Store last dimension values for scoring (before modification)
        with torch.no_grad():
            # Flatten to get all last dimension values across batch
            # Keep in bfloat16, just convert to Python list
            last_dim_vals = latent[..., -1].flatten()
            self.last_dim_values.extend(last_dim_vals.tolist())

        # Apply intervention to last latent dimension if mode is set
        if self.intervention_mode is not None:

            if self.intervention_mode == 'neutral':
                latent[..., -1] = 0
            # Use percentiles calculated during training from latent_dim_bounds
            elif self.latent_dim_bounds is not None:
                # Set last dimension based on intervention mode
                if self.intervention_mode == 'negative':
                    latent[..., -1] = self.latent_dim_bounds.lower
                elif self.intervention_mode == 'positive':
                    latent[..., -1] = self.latent_dim_bounds.upper

        # if self.intervention_mode is None do nothing

        # Decode (only last token)
        reconstructed_last_token = self.decoder(latent)

        # Inverse transform if enabled (only last token)
        # Keep all operations in bfloat16
        if self.transformation_metadata is not None:
            if self.transformation_metadata.type == 'scale':
                transformed_reconstructed_last_token = reconstructed_last_token
                reconstructed_last_token = self.inverse_scaler(reconstructed_last_token)

                # Compute transformed MSE without affecting gradients (only last token)
                with torch.no_grad():
                    # Ensure both tensors are in bfloat16 for consistent computation
                    trans_recon_bfloat16 = transformed_reconstructed_last_token.to(self.dtype)
                    trans_orig_bfloat16 = transformed_last_token.to(self.dtype)
                    # MSE with reduction='sum' gives sum of squared errors
                    self.transformed_mse += self.mse_loss(trans_recon_bfloat16, trans_orig_bfloat16).item()
            
            elif self.transformation_metadata.type == 'norm':
                transformed_reconstructed_last_token = reconstructed_last_token
                # Inverse RMSNorm using stored RMS values from forward pass
                reconstructed_last_token = self.inverse_rms_norm(reconstructed_last_token, rms_values)

                # Compute transformed MSE without affecting gradients (only last token)
                with torch.no_grad():
                    # Ensure both tensors are in bfloat16 for consistent computation
                    trans_recon_bfloat16 = transformed_reconstructed_last_token.to(self.dtype)
                    trans_orig_bfloat16 = transformed_last_token.to(self.dtype)
                    # MSE with reduction='sum' gives sum of squared errors
                    self.transformed_mse += self.mse_loss(trans_recon_bfloat16, trans_orig_bfloat16).item()

        # Compute MSE without affecting gradients (only last token)
        # Ensure both tensors are in the same dtype (bfloat16) to avoid precision issues
        with torch.no_grad():
            # Ensure both are in bfloat16 for consistent computation
            recon_bfloat16 = reconstructed_last_token.to(self.dtype)
            orig_bfloat16 = original_last_token.to(self.dtype)
            
            # Debug: Verify dtypes match (should both be bfloat16)
            assert recon_bfloat16.dtype == self.dtype, f"reconstructed dtype mismatch: {recon_bfloat16.dtype} vs {self.dtype}"
            assert orig_bfloat16.dtype == self.dtype, f"original dtype mismatch: {orig_bfloat16.dtype} vs {self.dtype}"
            
            # MSE with reduction='sum' gives sum of squared errors
            mse_this_batch = self.mse_loss(recon_bfloat16, orig_bfloat16).item()
            self.mse += mse_this_batch

        # Count only last token elements for proper averaging
        self.examples_count += reconstructed_last_token.numel()

        # Create output with all original tokens except replace last token with reconstructed
        # Convert back to original dtype to match hidden_states
        modified_hidden_states = hidden_states.clone()
        
        if using_attention_mask:
            # Put reconstructed token back at the correct position for each sequence
            batch_indices = torch.arange(batch_size, device=hidden_states.device)
            modified_hidden_states[batch_indices, last_token_indices, :] = reconstructed_last_token.squeeze(1).to(hidden_states.dtype)
        else:
            # Fallback: put at position -1
            modified_hidden_states[:, -1:, :] = reconstructed_last_token.to(hidden_states.dtype)

        return modified_hidden_states

    def reset_metrics(self):
        """Reset AE-specific metrics including last dimension value tracking."""
        super().reset_metrics()
        if self.transformation_metadata is not None:
            self.transformed_mse = 0
        # Reset tracking for last dimension values used in scoring
        self.last_dim_values = []
        # Note: Don't reset current_attention_mask - it should persist during a forward pass

    def get_metrics(self) -> Dict[str, float]:
        """Get AE-specific metrics including example scores normalized between -1 and 1."""
        metrics = super().get_metrics()
        if self.transformation_metadata is not None:
            # Report transformed_mse for both 'scale' and 'norm' types (MSE in transformed/normalized space)
            metrics['transformed_mse'] = self.transformed_mse / self.examples_count

        # Debug: add element count and batch count for verification
        metrics['num_elements'] = self.examples_count
        # Track number of batches processed (useful for generation with multiple passes)
        metrics['num_batches'] = len(self.last_dim_values)

        # Calculate scores for examples using percentiles from training
        if len(self.last_dim_values) > 0 and self.latent_dim_bounds is not None:
            # Use percentiles calculated during training
            percentile_1 = self.latent_dim_bounds.lower  # 1st percentile
            percentile_99 = self.latent_dim_bounds.upper  # 99th percentile

            # Normalize each value to [-1, 1] range using torch operations
            # Convert list to tensor (stays on same device as bounds)
            last_dim_vals = torch.tensor(self.last_dim_values, dtype=self.dtype)
            if percentile_99 == percentile_1:
                # Edge case: all training values were the same
                scores = torch.zeros_like(last_dim_vals).tolist()
            else:
                # Linear interpolation from [-1, 1], then clip
                scores = 2 * (last_dim_vals - percentile_1) / (percentile_99 - percentile_1) - 1
                scores = torch.clamp(scores, -1.0, 1.0).tolist()

            metrics['example_scores'] = scores
        else:
            # Return empty list if no values collected or no bounds provided
            metrics['example_scores'] = []

        return metrics


class RandomNoiseTransformation(BaseTransformation):
    """
    Random noise on the same positions as AETransformation: last non-padding token when a mask is set
    and seq_len > 1; otherwise the sole sequence position (e.g. one-token decode steps).
    """

    def __init__(self, target_mse: float, transformation_metadata: Optional[TransformationMetadata] = None, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.noise_std = np.sqrt(target_mse)
        self.dtype = dtype
        
        # Store transformation metadata
        self.transformation_metadata = transformation_metadata
        
        # Setup transformation-specific components based on type
        if transformation_metadata is not None:
            transformation_type = transformation_metadata.type
            
            # Validate transformation type
            if transformation_type not in ['scale', 'norm']:
                raise ValueError(
                    f"transformation_metadata.type must be 'scale' or 'norm', got {transformation_type}")
            
            if transformation_type == 'scale':
                # Scaling transformation requires fitted data (ScalerMetadata)
                if transformation_metadata.data is None:
                    raise ValueError("transformation_metadata.data (ScalerMetadata) required when type='scale'")
                self.scaler = StandardScaler(transformation_metadata.data.mean, transformation_metadata.data.std)
                self.transformed_mse = 0
            elif transformation_type == 'norm':
                # RMSNorm doesn't require fitted metadata - computed on-the-fly
                self.rms_norm = RMSNorm()
                self.inverse_rms_norm = InverseRMSNorm()
                self.transformed_mse = 0

        # Same as AETransformation: hook forwards do not receive the mask; notebook sets it before forward.
        self.current_attention_mask: Optional[torch.Tensor] = None

    def set_attention_mask(self, attention_mask: Optional[torch.Tensor]):
        """Set mask for the current forward (last non-padding token per row when seq_len > 1)."""
        self.current_attention_mask = attention_mask

    def transform(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Add random Gaussian noise ONLY to the last non-padding token per sequence (same rule as AETransformation).
        All other tokens are left unchanged.
        """
        batch_size, seq_length, _ = hidden_states.shape
        if attention_mask is None:
            attention_mask = self.current_attention_mask

        if attention_mask is not None and seq_length > 1:
            seq_lengths = attention_mask.sum(dim=1).long()
            last_token_indices = seq_lengths - 1
            batch_indices = torch.arange(batch_size, device=hidden_states.device)
            last_token = hidden_states[batch_indices, last_token_indices, :].unsqueeze(1)
            using_attention_mask = True
        else:
            last_token = hidden_states[:, -1:, :]
            last_token_indices = None
            using_attention_mask = False
        # Keep original for MSE computation - ensure it's in bfloat16 to match processing
        original_last_token = last_token.detach().to(self.dtype)  # Ensure bfloat16
        # Use same tensor for processing (already in correct dtype)
        last_token_dtype = original_last_token
        
        # Apply transformation if enabled (only last token)
        rms_values = None  # Store RMS values for inverse norm
        if self.transformation_metadata is not None:
            if self.transformation_metadata.type == 'scale':
                transformed_last_token = self.scaler(last_token_dtype)
            elif self.transformation_metadata.type == 'norm':
                # RMSNorm returns both normalized tensor and RMS values
                transformed_last_token, rms_values = self.rms_norm(last_token_dtype)
        else:
            transformed_last_token = last_token_dtype
        
        # Add noise to transformed last token
        noise = torch.randn_like(transformed_last_token) * self.noise_std
        noisy_transformed_last_token = transformed_last_token + noise
        
        # Compute transformed MSE if transformation is enabled
        if self.transformation_metadata is not None:
            with torch.no_grad():
                # Ensure both tensors are in bfloat16 for consistent computation
                noisy_trans_bfloat16 = noisy_transformed_last_token.to(self.dtype)
                trans_orig_bfloat16 = transformed_last_token.to(self.dtype)
                self.transformed_mse += self.mse_loss(noisy_trans_bfloat16, trans_orig_bfloat16).item()
            
            # Inverse transform to get back to original scale
            if self.transformation_metadata.type == 'scale':
                # Approximate inverse scaling: denormalize the noisy version
                noisy_last_token = (noisy_transformed_last_token * (self.transformation_metadata.data.std + 1e-5)) + self.transformation_metadata.data.mean
            elif self.transformation_metadata.type == 'norm':
                # Inverse RMSNorm using stored RMS values from forward pass
                noisy_last_token = self.inverse_rms_norm(noisy_transformed_last_token, rms_values)
        else:
            noisy_last_token = noisy_transformed_last_token

        # Compute MSE without affecting gradients (only last token)
        # Ensure both tensors are in the same dtype (bfloat16) to avoid precision issues
        with torch.no_grad():
            # Ensure both are in bfloat16 for consistent computation
            noisy_bfloat16 = noisy_last_token.to(self.dtype)
            orig_bfloat16 = original_last_token.to(self.dtype)
            self.mse += self.mse_loss(noisy_bfloat16, orig_bfloat16).item()

        # Count only last token elements for proper averaging
        self.examples_count += noisy_last_token.numel()

        modified_hidden_states = hidden_states.clone()
        if using_attention_mask:
            batch_indices = torch.arange(batch_size, device=hidden_states.device)
            modified_hidden_states[batch_indices, last_token_indices, :] = noisy_last_token.squeeze(1).to(
                hidden_states.dtype)
        else:
            modified_hidden_states[:, -1:, :] = noisy_last_token.to(hidden_states.dtype)

        return modified_hidden_states
    
    def reset_metrics(self):
        """Reset noise-specific metrics."""
        super().reset_metrics()
        if self.transformation_metadata is not None:
            self.transformed_mse = 0
    
    def get_metrics(self) -> Dict[str, float]:
        """Get noise-specific metrics."""
        metrics = super().get_metrics()
        if self.transformation_metadata is not None:
            # Report transformed_mse (MSE in transformed/normalized space)
            metrics['transformed_mse'] = self.transformed_mse / self.examples_count
        
        # Debug: add element count for verification
        metrics['num_elements'] = self.examples_count
        
        return metrics
