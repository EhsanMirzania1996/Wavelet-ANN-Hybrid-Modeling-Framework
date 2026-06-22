from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wavelet_ann.config import ExperimentConfig
from wavelet_ann.data import load_dataset
from wavelet_ann.features import PreparedDataset, build_feature_matrix
from wavelet_ann.metrics import format_metrics_text, metrics_table, regression_metrics
from wavelet_ann.model import NeuralNetworkRegressor, StandardScaler


def _split_time_series(
    prepared: PreparedDataset,
    test_size: float,
) -> tuple[slice, slice]:
    sample_count = prepared.X.shape[0]
    test_count = max(1, int(round(sample_count * test_size)))
    train_count = sample_count - test_count

    if train_count <= 0:
        raise ValueError("test_size is too large for the available number of samples.")

    return slice(0, train_count), slice(train_count, sample_count)


def _split_validation(
    train_count: int,
    validation_size: float,
) -> tuple[slice, slice]:
    validation_count = max(1, int(round(train_count * validation_size)))
    effective_train_count = train_count - validation_count

    if effective_train_count <= 0:
        raise ValueError("validation_size leaves no data for training.")

    return slice(0, effective_train_count), slice(effective_train_count, train_count)


def _prediction_frame(
    dates: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    partition: str,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Actual": actual,
            "Predicted": predicted,
        }
    )
    frame["Residual"] = frame["Actual"] - frame["Predicted"]
    frame["Partition"] = partition
    return frame


def _save_loss_curve(
    train_loss: list[float],
    validation_loss: list[float],
    output_path: Path,
) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(train_loss, label="Training Loss", linewidth=2)
    plt.plot(validation_loss, label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Wavelet-ANN Training History")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _save_prediction_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(12, 6))

    train_frame = predictions[predictions["Partition"] == "Train"]
    test_frame = predictions[predictions["Partition"] == "Test"]

    plt.plot(train_frame["Date"], train_frame["Actual"], label="Train Actual", color="#1f77b4", linewidth=1.8)
    plt.plot(train_frame["Date"], train_frame["Predicted"], label="Train Predicted", color="#2ca02c", linewidth=1.6)
    plt.plot(test_frame["Date"], test_frame["Actual"], label="Test Actual", color="#d62728", linewidth=1.8)
    plt.plot(test_frame["Date"], test_frame["Predicted"], label="Test Predicted", color="#ff7f0e", linewidth=1.6)
    plt.xlabel("Date")
    plt.ylabel("Target Value")
    plt.title("Actual vs Predicted Values Over Time")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _save_parity_plot(predictions: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(6.5, 6.5))

    train_frame = predictions[predictions["Partition"] == "Train"]
    test_frame = predictions[predictions["Partition"] == "Test"]

    plt.scatter(train_frame["Actual"], train_frame["Predicted"], alpha=0.65, label="Train", color="#1f77b4")
    plt.scatter(test_frame["Actual"], test_frame["Predicted"], alpha=0.75, label="Test", color="#d62728")

    min_value = min(predictions["Actual"].min(), predictions["Predicted"].min())
    max_value = max(predictions["Actual"].max(), predictions["Predicted"].max())
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--", color="black", linewidth=1.2)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Parity Plot")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_experiment(config: ExperimentConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    raw_dataframe = load_dataset(config)
    prepared = build_feature_matrix(raw_dataframe, config)

    train_slice, test_slice = _split_time_series(prepared, config.test_size)
    model_train_slice, validation_slice = _split_validation(train_slice.stop, config.validation_size)

    X_train_full = prepared.X[train_slice]
    y_train_full = prepared.y[train_slice]
    X_test = prepared.X[test_slice]
    y_test = prepared.y[test_slice]

    X_train = prepared.X[model_train_slice]
    y_train = prepared.y[model_train_slice].reshape(-1, 1)
    X_validation = prepared.X[validation_slice]
    y_validation = prepared.y[validation_slice].reshape(-1, 1)

    feature_scaler = StandardScaler().fit(X_train)
    target_scaler = StandardScaler().fit(y_train)

    X_train_scaled = feature_scaler.transform(X_train)
    X_validation_scaled = feature_scaler.transform(X_validation)
    X_train_full_scaled = feature_scaler.transform(X_train_full)
    X_test_scaled = feature_scaler.transform(X_test)

    y_train_scaled = target_scaler.transform(y_train)
    y_validation_scaled = target_scaler.transform(y_validation)

    model = NeuralNetworkRegressor(input_dim=X_train_scaled.shape[1], config=config)
    model.fit(
        X_train_scaled,
        y_train_scaled,
        X_validation_scaled,
        y_validation_scaled,
    )

    train_predictions_scaled = model.predict(X_train_full_scaled)
    test_predictions_scaled = model.predict(X_test_scaled)

    train_predictions = target_scaler.inverse_transform(train_predictions_scaled).ravel()
    test_predictions = target_scaler.inverse_transform(test_predictions_scaled).ravel()

    train_metrics = regression_metrics(y_train_full, train_predictions)
    test_metrics = regression_metrics(y_test, test_predictions)
    summary_table = metrics_table(train_metrics, test_metrics)
    summary_text = format_metrics_text(summary_table)

    train_frame = _prediction_frame(
        prepared.dates[train_slice],
        y_train_full,
        train_predictions,
        "Train",
    )
    test_frame = _prediction_frame(
        prepared.dates[test_slice],
        y_test,
        test_predictions,
        "Test",
    )
    combined_predictions = pd.concat([train_frame, test_frame], ignore_index=True)

    summary_table.to_csv(config.output_dir / "metrics_summary.csv", index=False)
    (config.output_dir / "metrics_summary.txt").write_text(summary_text, encoding="utf-8")
    train_frame.to_csv(config.output_dir / "train_predictions.csv", index=False)
    test_frame.to_csv(config.output_dir / "test_predictions.csv", index=False)
    combined_predictions.to_csv(config.output_dir / "all_predictions.csv", index=False)

    _save_loss_curve(
        model.history.train_loss,
        model.history.validation_loss,
        config.output_dir / "loss_curve.png",
    )
    _save_prediction_plot(
        combined_predictions,
        config.output_dir / "predictions_over_time.png",
    )
    _save_parity_plot(
        combined_predictions,
        config.output_dir / "parity_plot.png",
    )

    experiment_summary = {
        "configuration": config.to_dict(),
        "dataset_rows": int(raw_dataframe.shape[0]),
        "modeling_rows": int(prepared.X.shape[0]),
        "feature_count": int(prepared.X.shape[1]),
        "train_rows": int(X_train_full.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "best_epoch": int(model.history.best_epoch),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }
    (config.output_dir / "experiment_summary.json").write_text(
        json.dumps(experiment_summary, indent=2),
        encoding="utf-8",
    )

    print("\nWavelet-ANN experiment completed successfully.")
    print(f"Target column      : {config.target_column}")
    print(f"Dataset path       : {config.data_path}")
    print(f"Total raw rows     : {raw_dataframe.shape[0]}")
    print(f"Modeling rows      : {prepared.X.shape[0]}")
    print(f"Input feature count: {prepared.X.shape[1]}")
    print(f"Best epoch         : {model.history.best_epoch}")
    print("\nEvaluation summary")
    print(summary_text)
    print(f"\nSaved outputs to   : {config.output_dir.resolve()}")

