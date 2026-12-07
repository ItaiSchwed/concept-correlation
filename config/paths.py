"""
Centralized path configuration for all file paths and directories.

All paths are configured here. If a path depends on parameters, it's implemented as a method.
"""
import os
from pathlib import Path


class PathConfig:
    """Centralized configuration for all file paths and directories."""
    
    # Base directories
    TRAINING_ARTIFACTS_DIR = 'training_artifacts'
    DATA_DIR = 'data'
    PREPROCESSED_DIR = os.path.join('data', 'preprocessed')
    MODELS_DIR = os.path.join('training_artifacts', 'models')
    TRIALS_DIR_NAME = 'trials'
    
    @staticmethod
    def get_model_dir(model_id: str) -> str:
        """
        Get the directory path for a specific model.
        
        Args:
            model_id: The model identifier
            
        Returns:
            Path to the model directory: training_artifacts/models/{model_id}/
        """
        return os.path.join(PathConfig.MODELS_DIR, model_id)
    
    @staticmethod
    def get_model_path(model_id: str) -> str:
        """
        Get the path to save/load a trained model.
        
        Args:
            model_id: The model identifier
            
        Returns:
            Path to the model file: training_artifacts/models/{model_id}/model.dill
        """
        return os.path.join(PathConfig.get_model_dir(model_id), 'model.dill')
    
    @staticmethod
    def get_trials_dir(model_id: str) -> str:
        """
        Get the directory path for hyperparameter search trials.
        
        Args:
            model_id: The model identifier
            
        Returns:
            Path to the trials directory: training_artifacts/models/{model_id}/trials/
        """
        return os.path.join(PathConfig.get_model_dir(model_id), PathConfig.TRIALS_DIR_NAME)
    
    @staticmethod
    def get_trial_path(model_id: str, trial_number: int) -> str:
        """
        Get the path to save/load a specific trial result.
        
        Args:
            model_id: The model identifier
            trial_number: The trial number
            
        Returns:
            Path to the trial file: training_artifacts/models/{model_id}/trials/trial_{trial_number}.dill
        """
        return os.path.join(PathConfig.get_trials_dir(model_id), f'trial_{trial_number}.dill')
    
    @staticmethod
    def get_model_level_analysis_results_path(model_id: str) -> str:
        """
        Get the path to save/load model-level analysis results.
        
        Args:
            model_id: The model identifier
            
        Returns:
            Path to the model-level analysis results: training_artifacts/models/{model_id}/model_level_analysis_results.dill
        """
        return os.path.join(PathConfig.get_model_dir(model_id), 'model_level_analysis_results.dill')
    
    @staticmethod
    def get_preprocessed_data_path(pooling_method: str, n_tokens: int = None) -> str:
        """
        Get the path to save/load preprocessed data cache.
        
        Args:
            pooling_method: The pooling method used ('max', 'mean', 'cls', 'last_token', 'random_tokens')
            n_tokens: Number of tokens (only used for random_tokens method when n > 1)
            
        Returns:
            Path to the preprocessed data cache file
        """
        if pooling_method == 'random_tokens' and n_tokens is not None and n_tokens > 1:
            return os.path.join(PathConfig.PREPROCESSED_DIR, f'extracted_data_{pooling_method}_{n_tokens}.dill')
        else:
            return os.path.join(PathConfig.PREPROCESSED_DIR, f'extracted_data_{pooling_method}.dill')
    
    @staticmethod
    def get_visualization_path(model_id: str, filename: str = 'all_classifier_visualizations.png') -> str:
        """
        Get the path to save visualization files.
        
        Args:
            model_id: The model identifier
            filename: Name of the visualization file (default: 'all_classifier_visualizations.png')
            
        Returns:
            Path to the visualization file: training_artifacts/models/{model_id}/{filename}
        """
        return os.path.join(PathConfig.get_model_dir(model_id), filename)
    
    @staticmethod
    def ensure_model_dir(model_id: str) -> None:
        """
        Ensure the model directory exists, creating it if necessary.
        
        Args:
            model_id: The model identifier
        """
        model_dir = PathConfig.get_model_dir(model_id)
        os.makedirs(model_dir, exist_ok=True)
    
    @staticmethod
    def ensure_trials_dir(model_id: str) -> None:
        """
        Ensure the trials directory exists, creating it if necessary.
        
        Args:
            model_id: The model identifier
        """
        trials_dir = PathConfig.get_trials_dir(model_id)
        os.makedirs(trials_dir, exist_ok=True)
    
    @staticmethod
    def ensure_preprocessed_dir() -> None:
        """Ensure the preprocessed data directory exists, creating it if necessary."""
        os.makedirs(PathConfig.PREPROCESSED_DIR, exist_ok=True)










