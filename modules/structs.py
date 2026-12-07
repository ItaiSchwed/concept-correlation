from collections import namedtuple

Datasets = namedtuple('Datasets', ['train', 'eval', 'test'])
ConceptData = namedtuple('ConceptData', ['sentences', 'hidden_states', 'labels'])
DatasetData = namedtuple('DatasetData', ['X', 'y'])
Models = namedtuple('Models', ['encoder', 'decoder', 'adversarial'])
LatentDimBounds = namedtuple('LatentDimBounds', ['upper', 'lower'])
# TransformationMetadata holds type ('scale', 'norm', or None) and optional data (ScalerMetadata for 'scale', None otherwise)
TransformationMetadata = namedtuple('TransformationMetadata', ['type', 'data'])
# Updated to use single transformation_metadata field
TrainingResults = namedtuple('TrainingResults', ['models', 'hyper_parameters', 'latent_dim_bounds', 'best_scores', 'reconstruction_classifier', 'transformation_metadata'])
ScalerMetadata = namedtuple('ScalerMetadata', ['mean', 'std'])
