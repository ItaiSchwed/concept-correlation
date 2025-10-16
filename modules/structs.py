from collections import namedtuple

Datasets = namedtuple('Datasets', ['train', 'eval', 'test'])
ConceptData = namedtuple('ConceptData', ['sentences', 'hidden_states', 'labels'])
DatasetData = namedtuple('DatasetData', ['X', 'y'])
Models = namedtuple('Models', ['encoder', 'decoder', 'adversarial'])
LatentDimBounds = namedtuple('LatentDimBounds', ['upper', 'lower'])
TrainingResults = namedtuple('TrainingResults', ['models', 'hyper_parameters', 'latent_dim_bounds', 'best_scores'])
ScalerMetadata = namedtuple('ScalerMetadata', ['mean', 'std'])
