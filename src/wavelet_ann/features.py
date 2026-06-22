from __future__ import annotations

from dataclasses import dataclass
from math import log2

import numpy as np
import pandas as pd

from wavelet_ann.config import ExperimentConfig


@dataclass(slots=True)
class PreparedDataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    dates: np.ndarray
    modeling_frame: pd.DataFrame


def _ensure_power_of_two(value: int) -> None:
    if value <= 1 or value & (value - 1):
        raise ValueError("wavelet_window must be a power of two greater than 1.")


def haar_wavelet_coefficients(window: np.ndarray) -> np.ndarray:
    vector = np.asarray(window, dtype=float)
    _ensure_power_of_two(vector.size)

    current = vector.copy()
    details: list[np.ndarray] = []

    while current.size > 1:
        approximation = (current[0::2] + current[1::2]) / np.sqrt(2.0)
        detail = (current[0::2] - current[1::2]) / np.sqrt(2.0)
        details.append(detail)
        current = approximation

    return np.concatenate([current] + details[::-1])


def haar_feature_names(prefix: str, window_size: int) -> list[str]:
    _ensure_power_of_two(window_size)

    levels = int(log2(window_size))
    names = [f"{prefix}_haar_a_L{levels}_0"]

    for level in range(levels, 0, -1):
        coefficient_count = 2 ** (levels - level)
        for coefficient_index in range(coefficient_count):
            names.append(f"{prefix}_haar_d_L{level}_{coefficient_index}")

    return names


def build_feature_matrix(
    dataframe: pd.DataFrame,
    config: ExperimentConfig,
) -> PreparedDataset:
    _ensure_power_of_two(config.wavelet_window)

    numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()
    excluded = set(config.excluded_columns)

    if config.target_column not in numeric_columns:
        raise TypeError(f"Target column '{config.target_column}' must be numeric.")

    base_feature_columns = [
        column
        for column in numeric_columns
        if column not in {config.target_column, "Month"} and column not in excluded
    ]
    wavelet_columns = [
        column
        for column in numeric_columns
        if column not in {config.target_column, "Year", "Month"} and column not in excluded
    ]

    if not wavelet_columns:
        raise ValueError("No numeric predictor columns are available for wavelet feature generation.")

    target_series = dataframe[config.target_column].to_numpy(dtype=float)
    month_series = dataframe["Month"].to_numpy(dtype=float) if "Month" in dataframe.columns else None
    date_series = (
        dataframe["Date"].to_numpy()
        if "Date" in dataframe.columns
        else np.arange(len(dataframe))
    )

    start_index = max(config.lag_steps, config.wavelet_window)
    feature_names: list[str] = []
    feature_rows: list[list[float]] = []
    target_values: list[float] = []
    dates: list[object] = []

    base_arrays = {
        column: dataframe[column].to_numpy(dtype=float)
        for column in base_feature_columns
    }
    wavelet_arrays = {
        column: dataframe[column].to_numpy(dtype=float)
        for column in wavelet_columns
    }

    for index in range(start_index, len(dataframe)):
        row_features: list[float] = []
        row_feature_names: list[str] = []

        for column in base_feature_columns:
            row_features.append(float(base_arrays[column][index]))
            row_feature_names.append(column)

        if month_series is not None:
            angle = 2.0 * np.pi * month_series[index] / 12.0
            row_features.extend([np.sin(angle), np.cos(angle)])
            row_feature_names.extend(["Month_Sin", "Month_Cos"])

        row_features.append(float(index))
        row_feature_names.append("Time_Index")

        for lag in range(1, config.lag_steps + 1):
            row_features.append(float(target_series[index - lag]))
            row_feature_names.append(f"{config.target_column}_lag_{lag}")

        for column, values in wavelet_arrays.items():
            history_window = values[index - config.wavelet_window + 1 : index + 1]
            coefficients = haar_wavelet_coefficients(history_window)
            row_features.extend(coefficients.tolist())
            row_feature_names.extend(haar_feature_names(column, config.wavelet_window))

        target_window = target_series[index - config.wavelet_window : index]
        target_coefficients = haar_wavelet_coefficients(target_window)
        row_features.extend(target_coefficients.tolist())
        row_feature_names.extend(
            haar_feature_names(f"{config.target_column}_history", config.wavelet_window)
        )

        if not feature_names:
            feature_names = row_feature_names

        feature_rows.append(row_features)
        target_values.append(float(target_series[index]))
        dates.append(date_series[index])

    modeling_frame = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates),
            "Actual": target_values,
        }
    )

    return PreparedDataset(
        X=np.asarray(feature_rows, dtype=float),
        y=np.asarray(target_values, dtype=float),
        feature_names=feature_names,
        dates=np.asarray(dates),
        modeling_frame=modeling_frame,
    )

