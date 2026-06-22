from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wavelet_ann.config import ExperimentConfig


class StandardScaler:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> "StandardScaler":
        array = np.asarray(values, dtype=float)
        self.mean_ = array.mean(axis=0, keepdims=True)
        self.scale_ = array.std(axis=0, keepdims=True)
        self.scale_[self.scale_ == 0.0] = 1.0
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before calling transform.")
        array = np.asarray(values, dtype=float)
        return (array - self.mean_) / self.scale_

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before calling inverse_transform.")
        array = np.asarray(values, dtype=float)
        return array * self.scale_ + self.mean_


@dataclass(slots=True)
class TrainingHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


class NeuralNetworkRegressor:
    def __init__(self, input_dim: int, config: ExperimentConfig) -> None:
        self.input_dim = input_dim
        self.config = config
        self.rng = np.random.default_rng(config.random_seed)
        self.weights, self.biases = self._initialize_parameters()
        self.history = TrainingHistory(train_loss=[], validation_loss=[], best_epoch=0)

    def _initialize_parameters(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        layer_sizes = [self.input_dim, *self.config.hidden_layers, 1]
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []

        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            scale = np.sqrt(2.0 / fan_in)
            weights.append(self.rng.standard_normal((fan_in, fan_out)) * scale)
            biases.append(np.zeros((1, fan_out), dtype=float))

        return weights, biases

    @staticmethod
    def _relu(values: np.ndarray) -> np.ndarray:
        return np.maximum(values, 0.0)

    @staticmethod
    def _relu_derivative(values: np.ndarray) -> np.ndarray:
        return (values > 0.0).astype(float)

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        activations = [X]
        pre_activations: list[np.ndarray] = []
        current = X

        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            z_values = current @ weight + bias
            current = self._relu(z_values)
            pre_activations.append(z_values)
            activations.append(current)

        output = current @ self.weights[-1] + self.biases[-1]
        activations.append(output)
        return output, activations, pre_activations

    def _loss(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        mse = np.mean((predictions - targets) ** 2)
        l2_penalty = sum(np.sum(weight**2) for weight in self.weights)
        return float(mse + self.config.l2_alpha * l2_penalty / targets.shape[0])

    def _backward(
        self,
        targets: np.ndarray,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        batch_size = targets.shape[0]
        predictions = activations[-1]
        delta = 2.0 * (predictions - targets) / batch_size

        grad_weights: list[np.ndarray] = []
        grad_biases: list[np.ndarray] = []

        output_grad_w = activations[-2].T @ delta + (2.0 * self.config.l2_alpha * self.weights[-1] / batch_size)
        output_grad_b = np.sum(delta, axis=0, keepdims=True)
        grad_weights.insert(0, output_grad_w)
        grad_biases.insert(0, output_grad_b)

        next_delta = delta

        for layer_index in range(len(self.weights) - 2, -1, -1):
            next_delta = (next_delta @ self.weights[layer_index + 1].T) * self._relu_derivative(
                pre_activations[layer_index]
            )
            grad_w = activations[layer_index].T @ next_delta + (
                2.0 * self.config.l2_alpha * self.weights[layer_index] / batch_size
            )
            grad_b = np.sum(next_delta, axis=0, keepdims=True)
            grad_weights.insert(0, grad_w)
            grad_biases.insert(0, grad_b)

        return grad_weights, grad_biases

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_validation: np.ndarray,
        y_validation: np.ndarray,
    ) -> "NeuralNetworkRegressor":
        weight_moments = [np.zeros_like(weight) for weight in self.weights]
        bias_moments = [np.zeros_like(bias) for bias in self.biases]
        weight_velocities = [np.zeros_like(weight) for weight in self.weights]
        bias_velocities = [np.zeros_like(bias) for bias in self.biases]

        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8
        best_validation_loss = float("inf")
        best_parameters: tuple[list[np.ndarray], list[np.ndarray]] | None = None
        patience_counter = 0
        step = 0

        for epoch in range(self.config.epochs):
            indices = self.rng.permutation(X_train.shape[0])
            X_epoch = X_train[indices]
            y_epoch = y_train[indices]

            for batch_start in range(0, X_epoch.shape[0], self.config.batch_size):
                batch_end = batch_start + self.config.batch_size
                X_batch = X_epoch[batch_start:batch_end]
                y_batch = y_epoch[batch_start:batch_end]

                predictions, activations, pre_activations = self._forward(X_batch)
                grad_weights, grad_biases = self._backward(y_batch, activations, pre_activations)
                step += 1

                for layer_index in range(len(self.weights)):
                    grad_w = np.clip(
                        grad_weights[layer_index],
                        -self.config.gradient_clip,
                        self.config.gradient_clip,
                    )
                    grad_b = np.clip(
                        grad_biases[layer_index],
                        -self.config.gradient_clip,
                        self.config.gradient_clip,
                    )

                    weight_moments[layer_index] = beta1 * weight_moments[layer_index] + (1.0 - beta1) * grad_w
                    bias_moments[layer_index] = beta1 * bias_moments[layer_index] + (1.0 - beta1) * grad_b
                    weight_velocities[layer_index] = beta2 * weight_velocities[layer_index] + (1.0 - beta2) * (
                        grad_w**2
                    )
                    bias_velocities[layer_index] = beta2 * bias_velocities[layer_index] + (1.0 - beta2) * (
                        grad_b**2
                    )

                    weight_moment_hat = weight_moments[layer_index] / (1.0 - beta1**step)
                    bias_moment_hat = bias_moments[layer_index] / (1.0 - beta1**step)
                    weight_velocity_hat = weight_velocities[layer_index] / (1.0 - beta2**step)
                    bias_velocity_hat = bias_velocities[layer_index] / (1.0 - beta2**step)

                    self.weights[layer_index] -= self.config.learning_rate * weight_moment_hat / (
                        np.sqrt(weight_velocity_hat) + epsilon
                    )
                    self.biases[layer_index] -= self.config.learning_rate * bias_moment_hat / (
                        np.sqrt(bias_velocity_hat) + epsilon
                    )

            train_predictions, _, _ = self._forward(X_train)
            validation_predictions, _, _ = self._forward(X_validation)
            train_loss = self._loss(train_predictions, y_train)
            validation_loss = self._loss(validation_predictions, y_validation)

            self.history.train_loss.append(train_loss)
            self.history.validation_loss.append(validation_loss)

            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_parameters = (
                    [weight.copy() for weight in self.weights],
                    [bias.copy() for bias in self.biases],
                )
                self.history.best_epoch = epoch + 1
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.config.patience:
                    break

        if best_parameters is not None:
            self.weights, self.biases = best_parameters

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        predictions, _, _ = self._forward(np.asarray(X, dtype=float))
        return predictions

