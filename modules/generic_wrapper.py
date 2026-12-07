import torch
from torch import nn
from typing import Union, Dict, Any

from modules.transformations import BaseTransformation, AETransformation, RandomNoiseTransformation
from modules.linear_classifier import LinearClassifier
from modules.structs import TransformationMetadata, LatentDimBounds


class GenericLayerWrapper(nn.Module):
    """
    A generic wrapper for decoder layers that applies configurable transformations
    to the layer output. Supports both AE and random noise transformations.
    """
    
    def __init__(self, 
                 decoder_layer: nn.Module,
                 transformation: BaseTransformation):
        """
        Initialize the generic wrapper.
        
        Args:
            decoder_layer: The decoder layer to wrap
            transformation: The transformation to apply to layer outputs
        """
        super().__init__()
        self.decoder_layer = decoder_layer
        self.transformation = transformation
    
    def __getattr__(self, name):
        """Fallback: forward unknown attributes to the wrapped decoder_layer."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.decoder_layer, name)
    
    def forward(self, *args, **kwargs):
        """
        Forward pass through the decoder layer and apply transformation.
        """
        # 1) Run the original decoder layer
        outputs = self.decoder_layer(*args, **kwargs)
        
        # 2) Extract hidden states from the output in a structure-agnostic way
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        elif hasattr(outputs, "last_hidden_state"):
            hidden_states = outputs.last_hidden_state
        else:
            hidden_states = outputs
        
        # 3) Apply transformation
        transformed_hidden_states = self.transformation.transform(hidden_states)
        
        # 4) Reassemble the original output structure with transformed hidden states
        if isinstance(outputs, tuple):
            return (transformed_hidden_states,) + outputs[1:]
        elif hasattr(outputs, "last_hidden_state"):
            outputs.last_hidden_state = transformed_hidden_states
            return outputs
        else:
            return transformed_hidden_states
    
    def reset_metrics(self):
        """Reset transformation metrics."""
        self.transformation.reset_metrics()
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get transformation metrics."""
        return self.transformation.get_metrics()


# Convenience factory functions
def create_ae_wrapper(decoder_layer: nn.Module,
                      encoder: LinearClassifier,
                      decoder: LinearClassifier,
                      transformation_metadata: TransformationMetadata = None,
                      latent_dim_bounds: 'LatentDimBounds' = None,
                      dtype: torch.dtype = torch.bfloat16,  # Use bfloat16 for all tensor operations
                      intervention_mode: str = None) -> GenericLayerWrapper:
    """
    Create a generic wrapper with AE transformation.
    
    Args:
        decoder_layer: The decoder layer to wrap
        encoder: Encoder for AE transformation
        decoder: Decoder for AE transformation
        transformation_metadata: Optional transformation metadata (type + data)
        latent_dim_bounds: Optional latent dimension bounds (1% and 99% percentiles from training)
        dtype: Data type for computations
        intervention_mode: Optional intervention mode ('negative', 'neutral', 'positive', or None)
        
    Returns:
        GenericLayerWrapper with AE transformation
    """
    ae_transformation = AETransformation(encoder, decoder, transformation_metadata, latent_dim_bounds, dtype, intervention_mode)
    return GenericLayerWrapper(decoder_layer, ae_transformation)


def create_random_noise_wrapper(decoder_layer: nn.Module,
                               target_mse: float) -> GenericLayerWrapper:
    """
    Create a generic wrapper with random noise transformation.
    
    Args:
        decoder_layer: The decoder layer to wrap
        target_mse: Target MSE for the noise
        
    Returns:
        GenericLayerWrapper with random noise transformation
    """
    noise_transformation = RandomNoiseTransformation(target_mse)
    return GenericLayerWrapper(decoder_layer, noise_transformation)
