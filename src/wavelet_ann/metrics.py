from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    observed = np.asarray(y_true, dtype=float).ravel()
    predicted = np.asarray(y_pred, dtype=float).ravel()

    residuals = observed - predicted
    mae = float(np.mean(np.abs(residuals)))
    mse = float(np.mean(residuals**2))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(predicted - observed))

    denominator = np.sum((observed - observed.mean()) ** 2)
    r2 = float(1.0 - np.sum(residuals**2) / denominator) if denominator != 0 else float("nan")

    safe_observed = np.where(np.abs(observed) < 1e-8, np.nan, observed)
    mape = float(np.nanmean(np.abs(residuals / safe_observed)) * 100.0)

    smape_denominator = np.abs(observed) + np.abs(predicted)
    smape = float(
        np.nanmean(
            np.where(
                smape_denominator < 1e-8,
                np.nan,
                2.0 * np.abs(residuals) / smape_denominator,
            )
        )
        * 100.0
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE (%)": mape,
        "sMAPE (%)": smape,
        "Bias": bias,
    }


def metrics_table(train_metrics: dict[str, float], test_metrics: dict[str, float]) -> pd.DataFrame:
    table = pd.DataFrame(
        [
            {"Partition": "Train", **train_metrics},
            {"Partition": "Test", **test_metrics},
        ]
    )
    return table


def format_metrics_text(table: pd.DataFrame) -> str:
    formatted = table.copy()
    for column in formatted.columns:
        if column != "Partition":
            formatted[column] = formatted[column].map(lambda value: f"{value:.6f}")
    return formatted.to_string(index=False)

