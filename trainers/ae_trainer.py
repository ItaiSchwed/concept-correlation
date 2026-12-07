import os
from copy import deepcopy
from typing import Optional

import dill
import torch
import optuna
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import matthews_corrcoef, f1_score

from modules.linear_classifier import LinearClassifier
from modules.structs import Datasets, TrainingResults, DatasetData, LatentDimBounds, Models, ScalerMetadata, \
    TransformationMetadata
# Import for training reconstruction classifier
from trainers.token_classifier_trainer import train_token_classifier


class Trainer:

    def __init__(self):
        self.LATENT_DIM_ANNOTATION = 1  # The last 1 dimension of the middle layer
        self.BATCH_SIZE = 128
        self.NUM_EPOCHS = 100

        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                                   ("mps" if torch.backends.mps.is_available() else "cpu"))

    @staticmethod
    def load_model(model_id):
        """
        Load a trained model by its model_id.
        
        Args:
            model_id: The model identifier used during training
            
        Returns:
            TrainingResults: The loaded training results including models, hyperparameters, and scores
        """
        model_path = os.path.join('training_artifacts', 'models', model_id, f"model.dill")
        with open(model_path, 'rb') as f:
            return dill.load(f)

    @staticmethod
    def get_optuna_objective(scores, train_positive_rate,
                             ae_coefficient=0.1,
                             puller_coefficient=1,
                             adversarial_coefficient=1,
                             intervention_coefficient=10):
        """
        Calculate the Optuna objective score combining multiple objectives.
        
        Components:
        1. Puller score [0, 2]: Annotation dimension should contain class info
        2. Adversarial score [0, 2]: Main latent should NOT contain class info (random performance)
        3. AE score [0, 1]: Good reconstruction quality (low MSE)
        4. Intervention scores [0, ~4] → scaled to [0, ~1.333]: (only if reconstruction_classifier available)
           - Reconstructed quality [0, 2]: Concept preserved through encode→decode
           - Neutral randomness [0, 1]: Neutral intervention removes concept
           - Concept gap [0, ~1]: Large difference between reconstructed and neutral
           - Scaled by 0.333 to reduce weight relative to core objectives
        
        Returns:
            float: Objective score:
            - [0, 5] / 5 => [0, 1] during training
            - [0, ~6.333] / 6.333 => [0, ~1] with scaled interventions

        """
        # 1. Puller score (annotation dimension should classify well)
        # [0, 1] = ((([-1, 1] + 1) / 2) + [0, 1]) / 2 = ([0, 1] + [0, 1]) / 2 = [0, 2] / 2 = [0, 1]
        puller_score = (((scores['Puller']['mcc'] + 1) / 2) + scores['Puller']['f1']) / 2

        # 2. Adversarial score (main latent should be random)
        # For a dataset with positive rate p, random classifier (50/50 predictions) has:
        # expected F1 = p / (0.5 + p)
        random_f1 = train_positive_rate / (0.5 + train_positive_rate)
        max_gap_f1 = max(random_f1, 1 - random_f1)

        f1_distance = abs(scores['Adversarial']['f1'] - random_f1)
        scaled_f1_distance = f1_distance / max_gap_f1  # because min_gap_f1 = 0
        mcc_distance = abs(scores['Adversarial']['mcc'])  # MCC=0 for random

        # [0, 1] = (2 - ([0, 1] + [0, 1])) / 2 = (2 - [0, 2]) / 2 = [2, 0] / 2 = [0, 1]
        adversarial_score = (2 - (mcc_distance + scaled_f1_distance)) / 2

        # 3. AE score (good reconstruction)
        # [-inf, 1] = 1 - [0, inf] = [-inf, 1]
        ae_score = 1 - scores['AE']['loss']

        # 4. Intervention scores (only if reconstruction_classifier was used)
        if 'reconstructed' in scores and scores['reconstructed']['f1'] is not None:
            # 4a. Reconstructed should preserve concept (high F1/MCC)
            # [0, 1] = ([0, 1] + [0, 1]) / 2 = [0, 2] / 2 = [0, 1]
            reconstructed_quality = (scores['reconstructed']['f1'] + scores['reconstructed']['mcc']) / 2

            # 4b. Neutral should be random (F1 near random_f1, MCC near 0)
            neutral_f1_distance = abs(scores['neutral']['f1'] - random_f1)
            scaled_neutral_f1_distance = neutral_f1_distance / max_gap_f1
            neutral_mcc_distance = abs(scores['neutral']['mcc'])
            # [0, 1] = (2 - ([0, 1] + [0, 1])) / 2 = (2 - [0, 2]) / 2 = [2, 0] / 2 = [0, 1]
            neutral_randomness = (2 - (scaled_neutral_f1_distance + neutral_mcc_distance)) / 2  # [0, 1]

            # 4c. Concept gap (reconstructed should be much better than neutral)
            # [] = max(0, [0, 1] - [0, 1]) = max(0, [-1, 1]) = [0, 1]
            concept_gap_score = max(0, scores['reconstructed']['f1'] - scores['neutral']['f1'])

            # [0, 1] = ([0, 1] + [0, 1] + [0, 1]) / 3 = [0, 1]
            intervention_score = (reconstructed_quality + neutral_randomness + concept_gap_score) / 3

            coefficients_sum = puller_coefficient + adversarial_coefficient + ae_coefficient + intervention_coefficient

            # [0, 1] = α_1[0, 1] + α_2[0, 1] + α_3[-inf, 1] + α_4[0, 1] = [-inf, sum(α)] / sum(α) = [-inf, 1]
            return ((puller_coefficient * puller_score) +
                    (adversarial_coefficient * adversarial_score) +
                    (ae_coefficient * ae_score) +
                    (intervention_coefficient * intervention_score)) / coefficients_sum
        else:
            coefficients_sum = puller_coefficient + adversarial_coefficient + ae_coefficient
            # [0, 1] = α_1[0, 1] + α_2[0, 1] + α_3[-inf, 1] = [-inf, sum(α)] / sum(α) = [-inf, 1]
            return (puller_score + adversarial_score + ae_score) / coefficients_sum

    def train_model(self, datasets: Datasets, trial=None, model_id=None, save_dir=None, transformation=None,
                    evaluate_test=True, selection_objective=None, **hyper_parameters):
        """
        Train an autoencoder model with adversarial training in bfloat16.
        
        Args:
            datasets: Training, eval, and test datasets
            trial: Optuna trial object for hyperparameter optimization (optional)
            model_id: If provided, save/load the model at training_artifacts/models/{model_id}/model.dill
                     If model already exists, loads and returns it instead of retraining
            save_dir: Internal parameter for saving trial results during HP search
            transformation: Type of transformation to apply - 'scale', 'norm', or None
                          - 'scale': StandardScaler (requires fitted metadata from training data)
                          - 'norm': RMSNorm (computed on-the-fly, no fitted metadata needed)
                          - None: No transformation applied
            **hyper_parameters: Model hyperparameters
        """
        # Check if model already exists and load it
        if model_id is not None:
            model_path = os.path.join('training_artifacts', 'models', model_id, f"model.dill")
            if os.path.exists(model_path):
                print(f"Model '{model_id}' already exists. Loading from {model_path}")
                with open(model_path, 'rb') as f:
                    return dill.load(f)

        # Validate transformation parameter
        if transformation not in ['scale', 'norm', None]:
            raise ValueError(f"transformation must be 'scale', 'norm', or None, got {transformation}")

        # Create transformation_metadata based on transformation type
        if transformation == 'scale':
            # Calculate scaling metadata from training data (requires fitting)
            print("Calculating scaling metadata from training data...")
            with torch.no_grad():
                scaler_mean = datasets.train.X.mean(dim=0).to(torch.bfloat16)
                scaler_std = datasets.train.X.std(dim=0).to(torch.bfloat16)
            scaler_metadata = ScalerMetadata(mean=scaler_mean, std=scaler_std)
            transformation_metadata = TransformationMetadata(type='scale', data=scaler_metadata)
            print(f"✓ Scaling enabled (mean: {scaler_mean.mean():.4f}, std: {scaler_std.mean():.4f})")
        elif transformation == 'norm':
            # RMSNorm doesn't require fitted metadata - computed on-the-fly
            transformation_metadata = TransformationMetadata(type='norm', data=None)
            print("✓ RMSNorm enabled (computed on-the-fly, no fitted metadata)")
        else:
            # No transformation
            transformation_metadata = None
            print("✓ No transformation applied")

        input_dim = datasets.train.X.shape[1]
        latent_dim = int((2 ** hyper_parameters['ae_latent_dim_ratio']) * input_dim)
        print(f'input_dim={input_dim}, latent_dim={latent_dim}')

        # Always train in bfloat16 for consistency with inference
        train_dtype = torch.bfloat16
        print(f'Training with dtype: {train_dtype}')

        train_positive_rate = datasets.train.y.to(torch.bfloat16).mean().item()

        # Train a classifier on original data to evaluate intervention effects
        # This classifier is independent of the AE and used to measure classifiability
        # of reconstructed/neutral/positive/negative interventions throughout training
        print("\n--- Training Original Data Classifier (for intervention evaluation) ---")
        original_data_classifier = train_token_classifier(
            datasets,
            num_epochs=8,
            batch_size=self.BATCH_SIZE,
            device=self.DEVICE,
            evaluate_test=evaluate_test,
        )
        print("--- Original Data Classifier Training Complete ---\n")

        encoder = LinearClassifier(input_dim, latent_dim).to(self.DEVICE).to(train_dtype)
        decoder = LinearClassifier(latent_dim, input_dim).to(self.DEVICE).to(train_dtype)
        adversarial = LinearClassifier(latent_dim - self.LATENT_DIM_ANNOTATION, 1).to(self.DEVICE).to(train_dtype)

        reconstruction_loss_fn = nn.MSELoss()
        classification_loss_fn = nn.BCEWithLogitsLoss()

        optimizer = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=hyper_parameters['lr'],
                               weight_decay=hyper_parameters['weight_decay'])
        optimizer_adversarial = optim.Adam(adversarial.parameters(), lr=hyper_parameters['adversarial_lr'],
                                           weight_decay=hyper_parameters['adversarial_weight_decay'])

        train_dataset = TensorDataset(datasets.train.X, datasets.train.y)
        train_dataloader = DataLoader(train_dataset, batch_size=self.BATCH_SIZE, shuffle=True)

        best_objective_score = -float('inf')
        best_epoch = None
        best_models = None

        for epoch in range(hyper_parameters['num_epochs']):
            encoder.train()
            decoder.train()
            adversarial.train()

            for batch_idx, (X_batch, y_batch) in enumerate(train_dataloader):
                # Convert to training dtype
                X_batch = X_batch.to(self.DEVICE).to(train_dtype)
                y_batch = y_batch.to(self.DEVICE)
                # Convert y_batch to bfloat16 for loss functions
                y_batch_bf16 = y_batch.to(torch.bfloat16)

                # --- Training Autoencoder with Gradient Accumulation ---
                optimizer.zero_grad()

                # Accumulate gradients over training_ratio steps
                for accumulation_step in range(hyper_parameters['training_ratio']):
                    z = encoder(X_batch)
                    z_main = z[:, :-self.LATENT_DIM_ANNOTATION]
                    z_annotation = z[:, -self.LATENT_DIM_ANNOTATION:]

                    reconstructed_X = decoder(z)

                    # 1. Reconstruction loss
                    reconstruction_loss = reconstruction_loss_fn(reconstructed_X, X_batch)

                    # 2. Adversarial loss for Encoder (from L1)
                    adversarial_preds = adversarial(z_main)
                    adversarial_loss = classification_loss_fn(adversarial_preds.squeeze(), y_batch_bf16)

                    # 3. Helper loss for Encoder and L2
                    puller_loss = classification_loss_fn(z_annotation.squeeze(), y_batch_bf16)

                    # Combine all losses for E, D, and L2 optimization
                    total_loss = reconstruction_loss - hyper_parameters['lambda1'] * adversarial_loss + \
                                 hyper_parameters['lambda2'] * puller_loss

                    # Scale loss by accumulation steps for proper gradient averaging
                    (total_loss / hyper_parameters['training_ratio']).backward()

                # Update parameters once after accumulating gradients
                optimizer.step()

                # Cache the encoded representation from the last forward pass (reuse for adversarial training)
                # Detach to prevent gradients from adversarial training affecting the encoder
                z_main_cached = z_main.detach()

                # --- Training Adversary L1 with Gradient Accumulation ---
                adversarial.zero_grad()

                # Accumulate gradients over adversarial_training_ratio steps
                for accumulation_step in range(hyper_parameters['adversarial_training_ratio']):
                    # Reuse cached encoded representation instead of re-encoding
                    adversarial_preds = adversarial(z_main_cached)
                    adversarial_loss = classification_loss_fn(adversarial_preds.squeeze(), y_batch_bf16)

                    # Scale loss by accumulation steps for proper gradient averaging
                    (adversarial_loss / hyper_parameters['adversarial_training_ratio']).backward()

                # Update adversarial parameters once after accumulating gradients
                optimizer_adversarial.step()

            latent_dim_bounds = self.get_latent_dim_bounds(datasets.train, encoder)

            # During training, use original_data_classifier to evaluate interventions
            epoch_scores = self._evaluate(datasets.eval, encoder, decoder, adversarial,
                                          hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                          latent_dim_bounds.upper, latent_dim_bounds.lower,
                                          reconstruction_classifier=original_data_classifier)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{hyper_parameters['num_epochs']}], EVAL: "
                      f"AE Reconstruction: (Loss: ↓ {epoch_scores['AE']['loss']:.4f}), "
                      f"Adversarial: (F1: ↓ {epoch_scores['Adversarial']['f1']:.2f}, MCC: ↓ {epoch_scores['Adversarial']['mcc']:.2f}), "
                      f"Puller: (F1: ↑ {epoch_scores['Puller']['f1']:.2f}, MCC: ↑ {epoch_scores['Puller']['mcc']:.2f}), "
                      f"Neutral: (F1: ↓ {epoch_scores['neutral']['f1']:.2f}, MCC: ↓ {epoch_scores['neutral']['mcc']:.2f})")

            # Select checkpoints using the caller's validation objective when supplied.
            # Otherwise retain the project's existing Qwen objective unchanged.
            current_objective_score = (
                selection_objective(epoch_scores) if selection_objective is not None
                else self.get_optuna_objective(epoch_scores, train_positive_rate)
            )

            # Update best scores if current objective is better
            if current_objective_score > best_objective_score:
                best_epoch = epoch
                best_objective_score = current_objective_score
                best_models = Models(
                    encoder=deepcopy(encoder),
                    decoder=deepcopy(decoder),
                    adversarial=deepcopy(adversarial)
                )

            if trial is not None:
                trial.report(current_objective_score, epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

        latent_dim_bounds = self.get_latent_dim_bounds(datasets.train, best_models.encoder)

        # Final evaluation using the original_data_classifier
        best_scores = Datasets(
            train=self._evaluate(datasets.train,
                                 best_models.encoder, best_models.decoder, best_models.adversarial,
                                 hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                 latent_dim_bounds.upper, latent_dim_bounds.lower,
                                 original_data_classifier),

            eval=self._evaluate(datasets.eval,
                                best_models.encoder, best_models.decoder, best_models.adversarial,
                                hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                latent_dim_bounds.upper, latent_dim_bounds.lower,
                                original_data_classifier),

            test=(self._evaluate(datasets.test,
                                 best_models.encoder, best_models.decoder, best_models.adversarial,
                                 hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                 latent_dim_bounds.upper, latent_dim_bounds.lower,
                                 original_data_classifier) if evaluate_test else None),
        )

        print(f"Best epoch [{best_epoch}/{hyper_parameters['num_epochs']}], EVAL: "
              f"AE Reconstruction: (Loss: ↓ {best_scores.eval['AE']['loss']:.4f}), "
              f"Adversarial: (F1: ↓ {best_scores.eval['Adversarial']['f1']:.2f}, MCC: ↓ {best_scores.eval['Adversarial']['mcc']:.2f}), "
              f"Puller: (F1: ↑ {best_scores.eval['Puller']['f1']:.2f}, MCC: ↑ {best_scores.eval['Puller']['mcc']:.2f}), "
              f"Neutral: (F1: ↓ {best_scores.eval['neutral']['f1']:.2f}, MCC: ↓ {best_scores.eval['neutral']['mcc']:.2f})")

        # Store transformation_metadata in training_results for easy access during inference
        training_results = TrainingResults(
            models=best_models,
            hyper_parameters=hyper_parameters,
            latent_dim_bounds=latent_dim_bounds,
            best_scores=best_scores,
            reconstruction_classifier=original_data_classifier,
            transformation_metadata=transformation_metadata
        )

        # Save model if model_id is provided
        if model_id is not None:
            # Create model directory structure: training_artifacts/models/{model_id}/
            model_dir = os.path.join('training_artifacts', 'models', model_id)
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f"model.dill")
            with open(model_path, 'wb') as f:
                dill.dump(training_results, f)
            print(f"Model saved to {model_path}")

        # Save trial results during HP search
        if save_dir is not None and trial is not None:
            output_path = os.path.join(save_dir, f"trial_{trial.number}.dill")
            with open(output_path, "wb") as f:
                dill.dump(training_results, f)

        return training_results

    def get_latent_dim_bounds(self, train_dataset: DatasetData, encoder: LinearClassifier) -> LatentDimBounds:
        # Convert input to match encoder dtype
        X_train = train_dataset.X.to(next(encoder.parameters()).dtype)
        data = encoder(X_train)[:, -self.LATENT_DIM_ANNOTATION:].squeeze()
        # Calculate bounds - quantile requires float32 or float64, so convert temporarily
        data_float = data.float()
        lower_bound = torch.quantile(data_float, 0.01).item()
        upper_bound = torch.quantile(data_float, 0.99).item()
        return LatentDimBounds(upper=upper_bound, lower=lower_bound)

    def evaluate(self, dataset: DatasetData, training_results: TrainingResults):
        return self._evaluate(dataset,
                              training_results.models.encoder,
                              training_results.models.decoder,
                              training_results.models.adversarial,
                              training_results.hyper_parameters['lambda1'],
                              training_results.hyper_parameters['lambda2'],
                              training_results.latent_dim_bounds.upper,
                              training_results.latent_dim_bounds.lower,
                              training_results.reconstruction_classifier)

    def _evaluate(self, dataset,
                  encoder, decoder, adversarial,
                  lambda1, lambda2,
                  latent_dim_upper_bound, latent_dim_lower_bound,
                  reconstruction_classifier=None):
        """
        Redesigned evaluation that returns a dictionary structured for DataFrame creation.
        Returns: dict with models/interventions as keys, each containing loss/mse/f1/mcc scores.
        
        Args:
            reconstruction_classifier: Classifier trained on original data, used to evaluate
                                      classifiability of interventions (reconstructed/neutral/positive/negative).
                                      If None, intervention scores are not computed.
        """
        reconstruction_loss_fn = nn.MSELoss()

        with torch.no_grad():
            encoder.eval()
            decoder.eval()
            adversarial.eval()
            if reconstruction_classifier is not None:
                reconstruction_classifier.eval()

            # Convert input to match encoder dtype for evaluation
            X_eval = dataset.X.to(next(encoder.parameters()).dtype)
            y_eval = dataset.y

            # Encode and reconstruct
            Z = encoder(X_eval)
            X_hat = decoder(Z)
            reconstruction_loss = reconstruction_loss_fn(X_hat, X_eval).item()

            # --- 1. AE scores (loss and mse only) ---
            ae_scores = {
                'loss': reconstruction_loss,
                'mse': reconstruction_loss,  # Same as loss for AE
                'f1': None,
                'mcc': None
            }

            # --- 2. Adversarial scores (from z_main) ---
            adversarial_preds = adversarial(Z[:, :-self.LATENT_DIM_ANNOTATION]).squeeze()
            adversarial_full = self.get_linear_classifier_scores(y_eval, adversarial_preds)
            adversarial_scores = {
                'loss': adversarial_full['loss'],
                'mse': None,
                'f1': adversarial_full['f1'],
                'mcc': adversarial_full['mcc']
            }

            # --- 3. Puller scores (from z_annotation) ---
            puller_preds = Z[:, -self.LATENT_DIM_ANNOTATION:].squeeze()
            puller_full = self.get_linear_classifier_scores(y_eval, puller_preds)
            puller_scores = {
                'loss': puller_full['loss'],
                'mse': None,
                'f1': puller_full['f1'],
                'mcc': puller_full['mcc']
            }

            # --- 4. Calculate total loss for entire model ---
            total_loss = (reconstruction_loss - lambda1 * adversarial_full['loss'] +
                          lambda2 * puller_full['loss'])

            # --- 5. Reconstructed scores (combines entire_model total_loss with reconstruction metrics) ---
            # Initialize with reconstruction loss and mse
            reconstructed_scores = {
                'loss': total_loss,  # Total loss of entire model
                'mse': reconstruction_loss,  # Reconstruction MSE
                'f1': None,
                'mcc': None
            }

            # Add f1 and mcc if reconstruction_classifier is provided
            if reconstruction_classifier is not None:
                reconstructed_preds = reconstruction_classifier(X_hat).squeeze()
                reconstructed_metrics = self._get_classifier_metrics(y_eval, reconstructed_preds)
                reconstructed_scores['f1'] = reconstructed_metrics['f1']
                reconstructed_scores['mcc'] = reconstructed_metrics['mcc']

            # --- 6. Other intervention scores: neutral, positive, negative ---
            # Only compute if reconstruction_classifier is provided
            intervention_scores = {}
            if reconstruction_classifier is not None:
                intervention_scores = self._evaluate_other_interventions(
                    dataset, encoder, decoder, reconstruction_classifier,
                    latent_dim_upper_bound, latent_dim_lower_bound
                )

        # Combine all scores into the final structure
        result = {
            'AE': ae_scores,
            'Adversarial': adversarial_scores,
            'Puller': puller_scores,
            'reconstructed': reconstructed_scores,  # Combined entire_model + reconstructed
        }
        # Add other intervention scores if they were computed
        if intervention_scores:
            result.update(intervention_scores)

        return result

    def _evaluate_other_interventions(self, dataset, encoder, decoder, reconstruction_classifier,
                                      latent_dim_upper_bound, latent_dim_lower_bound):
        """
        Evaluate interventions (neutral, positive, negative) on the latent annotation dimension.
        For each intervention, compute MSE and classify using reconstruction_classifier.
        
        Returns: dict with keys 'neutral', 'positive', 'negative'
        """
        mse_fn = nn.MSELoss()
        X_eval = dataset.X.to(next(encoder.parameters()).dtype)
        y_eval = dataset.y

        # Encode once
        Z_original = encoder(X_eval)

        interventions = {}

        # 1. Neutral intervention (annotation = 0 + noise)
        # Add noise to 0: random values between -0.01 and +0.01 (1% above and below 0)
        Z_neutral = Z_original.clone()
        noise = torch.rand(Z_neutral[:, -self.LATENT_DIM_ANNOTATION:].shape, device=Z_neutral.device,
                           dtype=Z_neutral.dtype) * 0.02 - 0.01
        Z_neutral[:, -self.LATENT_DIM_ANNOTATION:] = noise
        X_neutral = decoder(Z_neutral)
        neutral_mse = mse_fn(X_neutral, X_eval).item()
        neutral_preds = reconstruction_classifier(X_neutral).squeeze()
        neutral_metrics = self._get_classifier_metrics(y_eval, neutral_preds)
        interventions['neutral'] = {
            'loss': None,
            'mse': neutral_mse,
            'f1': neutral_metrics['f1'],
            'mcc': neutral_metrics['mcc']
        }

        # 2. Positive intervention (annotation = upper_bound)
        Z_positive = Z_original.clone()
        Z_positive[:, -self.LATENT_DIM_ANNOTATION:] = latent_dim_upper_bound
        X_positive = decoder(Z_positive)
        positive_mse = mse_fn(X_positive, X_eval).item()
        positive_preds = reconstruction_classifier(X_positive).squeeze()
        positive_metrics = self._get_classifier_metrics(y_eval, positive_preds)
        interventions['positive'] = {
            'loss': None,
            'mse': positive_mse,
            'f1': positive_metrics['f1'],
            'mcc': positive_metrics['mcc']
        }

        # 3. Negative intervention (annotation = lower_bound)
        Z_negative = Z_original.clone()
        Z_negative[:, -self.LATENT_DIM_ANNOTATION:] = latent_dim_lower_bound
        X_negative = decoder(Z_negative)
        negative_mse = mse_fn(X_negative, X_eval).item()
        negative_preds = reconstruction_classifier(X_negative).squeeze()
        negative_metrics = self._get_classifier_metrics(y_eval, negative_preds)
        interventions['negative'] = {
            'loss': None,
            'mse': negative_mse,
            'f1': negative_metrics['f1'],
            'mcc': negative_metrics['mcc']
        }

        return interventions

    @staticmethod
    def _get_classifier_metrics(y_true, y_pred_raw):
        """
        Calculate F1 and MCC from classifier predictions (without loss).
        """
        preds_binary = (y_pred_raw > 0).bool()
        f1 = f1_score(y_true.cpu().numpy(), preds_binary.cpu().numpy(), zero_division=0)
        mcc = matthews_corrcoef(y_true.cpu().numpy(), preds_binary.cpu().numpy())
        return {'f1': f1, 'mcc': mcc}

    @staticmethod
    def get_linear_classifier_scores(gold, preds):
        classification_loss_fn = nn.BCEWithLogitsLoss()
        loss = classification_loss_fn(preds, gold.to(torch.bfloat16)).item()
        # Convert to bool for binary predictions (numpy compatible)
        preds_binary = (preds > 0).bool()
        f1 = f1_score(gold.cpu().numpy(), preds_binary.cpu().numpy(), zero_division=0)
        mcc = matthews_corrcoef(gold.cpu().numpy(), preds_binary.cpu().numpy())
        return {'loss': loss, 'f1': f1, 'mcc': mcc}

    def _hp_objective(self, datasets: Datasets, trial, save_dir, transformation,
                      num_epochs: Optional[int] = None):

        train_positive_rate = datasets.train.y.to(torch.bfloat16).mean().item()
        # Hyperparameters to tune

        params = {
            'lr': trial.suggest_float("lr", 1e-5, 1e-2, log=True),
            'adversarial_lr': trial.suggest_float("adversarial_lr", 1e-5, 1e-2, log=True),
            'lambda1': trial.suggest_float("lambda1", 0.1, 5.),
            'lambda2': trial.suggest_float("lambda2", 0.1, 5.),
            'weight_decay': trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            'adversarial_weight_decay': trial.suggest_float("adversarial_weight_decay", 1e-6, 1e-2, log=True),
            'training_ratio': trial.suggest_int("training_ratio", 1, 5),
            'adversarial_training_ratio': trial.suggest_int("adversarial_training_ratio", 1, 5),
            'ae_latent_dim_ratio': trial.suggest_int("ae_latent_dim_ratio", -2, 2),
            'num_epochs': num_epochs if num_epochs is not None else self.NUM_EPOCHS
        }

        # Train the model using the extracted function (save_dir used for trial results)
        # transformation flag controls the type of transformation applied
        training_results: TrainingResults = self.train_model(datasets,
                                                             trial=trial, save_dir=save_dir,
                                                             transformation=transformation, **params)

        # Optuna's objective will now use the metrics from the best epoch
        objective = self.get_optuna_objective(training_results.best_scores.eval, train_positive_rate)

        return objective

    def hp_search_train(self, datasets: Datasets, n_trials, model_id, transformation='scale',
                        search_num_epochs: Optional[int] = None,
                        use_pruner: bool = True,
                        pruner_n_startup_trials: int = 10,
                        pruner_n_warmup_epochs: int = 15):
        """
        Run hyperparameter search using Optuna.
        
        Args:
            datasets: Training, eval, and test datasets
            n_trials: Number of trials to run
            model_id: Model identifier - all results saved to training_artifacts/models/{model_id}/
                     - Trial results: training_artifacts/models/{model_id}/trials/trial_*.dill
                     - Best model: training_artifacts/models/{model_id}/model.dill
                     If model already exists, loads and returns it instead of running HP search
            transformation: Type of transformation to apply - 'scale', 'norm', or None
            search_num_epochs: Epochs per trial during search (default: self.NUM_EPOCHS). Lower values
                     speed up screening; the saved best model is only trained for this many epochs.
            use_pruner: If True, use MedianPruner so trials worse than peer median at an epoch can stop early.
            pruner_n_startup_trials: First this many trials are never pruned (MedianPruner).
            pruner_n_warmup_epochs: No pruning for the first this many epochs within each trial.
        """
        # Check if model already exists and load it
        model_dir = os.path.join('training_artifacts', 'models', model_id)
        best_model_path = os.path.join(model_dir, f"model.dill")

        if os.path.exists(best_model_path):
            print(f"Model '{model_id}' already exists. Loading from {best_model_path}")
            with open(best_model_path, 'rb') as f:
                return dill.load(f)

        # Create directory structure: training_artifacts/models/{model_id}/trials/
        trials_dir = os.path.join(model_dir, 'trials')
        os.makedirs(trials_dir, exist_ok=True)

        epochs = search_num_epochs if search_num_epochs is not None else self.NUM_EPOCHS
        pruner = None
        if use_pruner:
            pruner = optuna.pruners.MedianPruner(
                n_startup_trials=pruner_n_startup_trials,
                n_warmup_steps=pruner_n_warmup_epochs,
                interval_steps=1,
            )

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=pruner,
        )
        study.optimize(
            lambda trial: self._hp_objective(
                datasets, trial, trials_dir, transformation, num_epochs=epochs,
            ),
            n_trials=n_trials,
        )

        print("\n--- Optuna Study Complete ---")
        best_trial = study.best_trial
        print(f"Best trial: {best_trial.value:.4f}")
        print("Best hyperparameters: ")
        print(best_trial.params)

        # Load best trial and save as the main model
        best_trial_path = os.path.join(trials_dir, f"trial_{best_trial.number}.dill")

        with open(best_trial_path, "rb") as read_file:
            training_output = dill.load(read_file)

        # Save best model with model_id (same location as train_model)
        with open(best_model_path, 'wb') as f:
            dill.dump(training_output, f)
        print(f"Best model saved to {best_model_path}")

        # Return best model
        return training_output
