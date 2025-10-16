import os
from copy import deepcopy

import dill
import torch
import optuna
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import matthews_corrcoef, f1_score

from modules.linear_classifier import LinearClassifier
from modules.structs import Datasets, TrainingResults, DatasetData, LatentDimBounds, Models


class Trainer:

    def __init__(self):
        self.LATENT_DIM_ANNOTATION = 1  # The last 1 dimension of the middle layer
        self.BATCH_SIZE = 128
        self.NUM_EPOCHS = 100

        self.DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                                   ("mps" if torch.backends.mps.is_available() else "cpu"))

    @staticmethod
    def _get_optuna_objective(scores, train_positive_rate):
        puller_score = scores['puller']['mcc'] + scores['puller']['f1']

        # Assuming a dataset with a positive_rata pr=x, the expected scores are: precision = x, recall = 0.5, f1 = pr / (0.5 + pr)
        random_f1 = train_positive_rate / (0.5 + train_positive_rate)
        max_gap_f1 = max(random_f1, 1 - random_f1)
        f1_distance = abs(scores['adversarial']['f1'] - random_f1)
        scaled_f1_distance = f1_distance / max_gap_f1

        mcc_distance = abs(scores['adversarial']['mcc'])  # already in [0,1]

        adversarial_score = 2 - (mcc_distance + scaled_f1_distance)

        ae_score = 1 - scores['ae']['reconstruction_loss']
        return puller_score + adversarial_score + ae_score

    def train_model(self, datasets: Datasets, trial=None, **hyper_parameters):

        input_dim = datasets.train.X.shape[1]
        latent_dim = int((2 ** hyper_parameters['ae_latent_dim_ratio']) * input_dim)
        print(f'input_dim={input_dim}, latent_dim={latent_dim}')

        train_positive_rate = datasets.train.y.float().mean().item()

        encoder = LinearClassifier(input_dim, latent_dim).to(self.DEVICE)
        decoder = LinearClassifier(latent_dim, input_dim).to(self.DEVICE)
        adversarial = LinearClassifier(latent_dim - self.LATENT_DIM_ANNOTATION, 1).to(self.DEVICE)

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
                X_batch, y_batch = X_batch.to(self.DEVICE), y_batch.to(self.DEVICE)

                # --- Training Autoencoder ---
                for _ in range(hyper_parameters['training_ratio']):
                    optimizer.zero_grad()

                    z = encoder(X_batch)
                    z_main = z[:, :-self.LATENT_DIM_ANNOTATION]
                    z_annotation = z[:, -self.LATENT_DIM_ANNOTATION:]

                    reconstructed_X = decoder(z)

                    # 1. Reconstruction loss
                    reconstruction_loss = reconstruction_loss_fn(reconstructed_X, X_batch)

                    # 2. Adversarial loss for Encoder (from L1)
                    adversarial_preds = adversarial(z_main)
                    adversarial_loss = classification_loss_fn(adversarial_preds.squeeze(), y_batch.float())

                    # 3. Helper loss for Encoder and L2
                    puller_loss = classification_loss_fn(z_annotation.squeeze(), y_batch.float())

                    # Combine all losses for E, D, and L2 optimization
                    total_loss = reconstruction_loss - hyper_parameters['lambda1'] * adversarial_loss + \
                                 hyper_parameters[
                                     'lambda2'] * puller_loss
                    total_loss.backward()
                    optimizer.step()

                # --- Training Adversary L1 ---
                for _ in range(hyper_parameters['adversarial_training_ratio']):
                    adversarial.zero_grad()
                    z_detached = encoder(X_batch).detach()
                    z_main_detached = z_detached[:, :-self.LATENT_DIM_ANNOTATION]
                    adversarial_preds = adversarial(z_main_detached)
                    adversarial_loss = classification_loss_fn(adversarial_preds.squeeze(), y_batch.float())
                    adversarial_loss.backward()
                    optimizer_adversarial.step()

            latent_dim_bounds = self.get_latent_dim_bounds(datasets.train, encoder)

            epoch_scores = self._evaluate(datasets.eval, encoder, decoder, adversarial,
                                          hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                          latent_dim_bounds.upper, latent_dim_bounds.lower)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch + 1}/{hyper_parameters['num_epochs']}], EVAL losses: "
                      f"total: {epoch_scores['ae']['total_loss']:.4f}, "
                      f"AE Reconstruction: {epoch_scores['ae']['reconstruction_loss']:.4f}, "
                      f"Adversarial: {epoch_scores['adversarial']['loss']:.4f} "
                      f"(F1: {epoch_scores['adversarial']['f1']:.2f}, MCC: {epoch_scores['adversarial']['mcc']:.2f}), "
                      f"Puller: {epoch_scores['puller']['loss']:.4f} "
                      f"(F1: {epoch_scores['puller']['f1']:.2f}, MCC: {epoch_scores['puller']['mcc']:.2f})")

            # Calculate the objective score for the current epoch using MCC
            current_objective_score = self._get_optuna_objective(epoch_scores, train_positive_rate)

            # Update best scores if current objective is better
            if current_objective_score > best_objective_score:
                best_epoch = epoch
                best_objective_score = current_objective_score
                best_models = Models(
                    encoder=deepcopy(encoder),
                    decoder=deepcopy(decoder),
                    adversarial=deepcopy(adversarial)
                )

            # Report intermediate values to Optuna for pruning
            if trial:
                trial.report(current_objective_score, epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

        latent_dim_bounds = self.get_latent_dim_bounds(datasets.train, best_models.encoder)

        best_scores = Datasets(
            train=self._evaluate(datasets.train,
                                 best_models.encoder, best_models.decoder, best_models.adversarial,
                                 hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                 latent_dim_bounds.upper, latent_dim_bounds.lower),

            eval=self._evaluate(datasets.eval,
                                best_models.encoder, best_models.decoder, best_models.adversarial,
                                hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                latent_dim_bounds.upper, latent_dim_bounds.lower),

            test=self._evaluate(datasets.test,
                                best_models.encoder, best_models.decoder, best_models.adversarial,
                                hyper_parameters['lambda1'], hyper_parameters['lambda2'],
                                latent_dim_bounds.upper, latent_dim_bounds.lower),
        )

        print(f"Best epoch [{best_epoch}/{hyper_parameters['num_epochs']}], EVAL scores: "
              f"total: {best_scores.eval['ae']['total_loss']:.4f}, "
              f"AE Reconstruction: {best_scores.eval['ae']['reconstruction_loss']:.4f}, "
              f"Adversarial: {best_scores.eval['adversarial']['loss']:.4f} "
              f"(F1: {best_scores.eval['adversarial']['f1']:.2f}, MCC: {best_scores.eval['adversarial']['mcc']:.2f}), "
              f"Puller: {best_scores.eval['puller']['loss']:.4f} "
              f"(F1: {best_scores.eval['puller']['f1']:.2f}, MCC: {best_scores.eval['puller']['mcc']:.2f})")

        print(f"Best epoch [{best_epoch}/{hyper_parameters['num_epochs']}], TEST scores: "
              f"total: {best_scores.test['ae']['total_loss']:.4f}, "
              f"AE Reconstruction: {best_scores.test['ae']['reconstruction_loss']:.4f}, "
              f"Adversarial: {best_scores.test['adversarial']['loss']:.4f} "
              f"(F1: {best_scores.test['adversarial']['f1']:.2f}, MCC: {best_scores.test['adversarial']['mcc']:.2f}), "
              f"Puller: {best_scores.test['puller']['loss']:.4f} "
              f"(F1: {best_scores.test['puller']['f1']:.2f}, MCC: {best_scores.test['puller']['mcc']:.2f})")

        return TrainingResults(
            models=best_models,
            hyper_parameters=hyper_parameters,
            latent_dim_bounds=latent_dim_bounds,
            best_scores=best_scores
        )

    def get_latent_dim_bounds(self, train_dataset: DatasetData, encoder: LinearClassifier) -> LatentDimBounds:
        data = encoder(train_dataset.X)[:, -self.LATENT_DIM_ANNOTATION:].squeeze()
        # Calculate bounds
        lower_bound = torch.quantile(data, 0.01).item()
        upper_bound = torch.quantile(data, 0.99).item()
        return LatentDimBounds(upper=upper_bound, lower=lower_bound)

    def evaluate(self, dataset: DatasetData, training_results: TrainingResults):
        return self._evaluate(dataset,
                              training_results.models.encoder,
                              training_results.models.decoder,
                              training_results.models.adversarial,
                              training_results.hyper_parameters['lambda1'],
                              training_results.hyper_parameters['lambda2'],
                              training_results.latent_dim_bounds.upper,
                              training_results.latent_dim_bounds.lower)

    def _evaluate(self, dataset,
                  encoder, decoder, adversarial,
                  lambda1, lambda2,
                  latent_dim_upper_bound, latent_dim_lower_bound):

        reconstruction_loss_fn = nn.MSELoss()

        with torch.no_grad():
            encoder.eval()
            decoder.eval()
            adversarial.eval()

            Z = encoder(dataset.X)

            X_hat = decoder(Z)
            reconstruction_loss = reconstruction_loss_fn(X_hat, dataset.X).item()

            adversarial_preds = adversarial(Z[:, :-self.LATENT_DIM_ANNOTATION]).squeeze()
            adversarial_scores = self.get_linear_classifier_scores(dataset.y, adversarial_preds)

            puller_preds = Z[:, -self.LATENT_DIM_ANNOTATION:].squeeze()
            puller_scores = self.get_linear_classifier_scores(dataset.y, puller_preds)

            total_loss = (reconstruction_loss - lambda1 * adversarial_scores['loss'] + lambda2 * puller_scores['loss'])

            ae_losses = {
                'reconstruction_loss': reconstruction_loss,
                'total_loss': total_loss
            }

            mses = self.get_mses(dataset, encoder, decoder, latent_dim_lower_bound, latent_dim_upper_bound)

        return {
            'puller': puller_scores,
            'adversarial': adversarial_scores,
            'ae': ae_losses,
            'mses': mses
        }

    def get_mses(self, dataset, encoder, decoder, latent_dim_lower_bound, latent_dim_upper_bound):
        mse = nn.MSELoss()
        mses = {}
        Z = encoder(dataset.X)
        X_hat = decoder(Z)
        mses['reconstruction'] = mse(X_hat, dataset.X).item()
        Z[:, -self.LATENT_DIM_ANNOTATION:] = 0
        X_hat = decoder(Z)
        mses['neutral'] = mse(X_hat, dataset.X).item()
        Z[:, -self.LATENT_DIM_ANNOTATION:] = latent_dim_upper_bound
        X_hat = decoder(Z)
        mses['positive'] = mse(X_hat, dataset.X).item()
        Z[:, -self.LATENT_DIM_ANNOTATION:] = latent_dim_lower_bound
        X_hat = decoder(Z)
        mses['negative'] = mse(X_hat, dataset.X).item()
        return mses

    @staticmethod
    def get_linear_classifier_scores(gold, preds):
        classification_loss_fn = nn.BCEWithLogitsLoss()
        loss = classification_loss_fn(preds, gold.float()).item()
        preds_binary = (preds > 0).float()
        f1 = f1_score(gold.cpu().numpy(), preds_binary.cpu().numpy(), zero_division=0)
        mcc = matthews_corrcoef(gold.cpu().numpy(), preds_binary.cpu().numpy())
        return {'loss': loss, 'f1': f1, 'mcc': mcc}

    def _hp_objective(self, datasets: Datasets, trial, save_dir):

        train_positive_rate = datasets.train.y.float().mean().item()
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
            'num_epochs': self.NUM_EPOCHS
        }

        # Train the model using the extracted function
        training_results: TrainingResults = self.train_model(datasets, **params, trial=trial)

        # Optuna's objective will now use the metrics from the best epoch
        objective = self._get_optuna_objective(training_results.best_scores.eval, train_positive_rate)

        output_path = os.path.join(save_dir, f"trial_{trial.number}.dill")
        with open(output_path, "wb") as f:
            dill.dump(training_results, f)

        return objective

    def hp_search_train(self, datasets: Datasets, n_trials, save_dir):
        os.makedirs(save_dir)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(lambda trial: self._hp_objective(datasets, trial, save_dir), n_trials=n_trials)

        print("\n--- Optuna Study Complete ---")
        best_trial = study.best_trial
        print(f"Best trial: {best_trial.value:.4f}")
        print("Best hyperparameters: ")
        print(best_trial.params)

        # Load and save best training_output
        best_trial_path = os.path.join(save_dir, f"trial_{best_trial.number}.dill")
        best_path = os.path.join(save_dir, f"best_trial.dill")

        with open(best_trial_path, "rb") as read_file, open(best_path, "wb") as write_file:
            training_output = dill.load(read_file)
            dill.dump(training_output, write_file)

        # Return best model artifacts
        return training_output
