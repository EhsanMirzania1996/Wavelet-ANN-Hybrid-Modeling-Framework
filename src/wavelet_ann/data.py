from __future__ import annotations

from pathlib import Path

import pandas as pd

from wavelet_ann.config import ExperimentConfig


def load_dataset(config: ExperimentConfig) -> pd.DataFrame:
    if not Path(config.data_path).exists():
        raise FileNotFoundError(f"Dataset not found: {config.data_path}")

    dataframe = pd.read_excel(config.data_path, sheet_name=config.sheet_name)
    dataframe.columns = [str(column).strip() for column in dataframe.columns]

    if config.target_column not in dataframe.columns:
        available = ", ".join(dataframe.columns)
        raise KeyError(
            f"Target column '{config.target_column}' was not found. Available columns: {available}"
        )

    if {"Year", "Month"}.issubset(dataframe.columns):
        dataframe["Date"] = pd.to_datetime(
            {
                "year": dataframe["Year"].astype(int),
                "month": dataframe["Month"].astype(int),
                "day": 1,
            }
        )
        dataframe = dataframe.sort_values("Date").reset_index(drop=True)

    numeric_columns = dataframe.select_dtypes(include="number").columns.tolist()
    dataframe[numeric_columns] = (
        dataframe[numeric_columns]
        .interpolate(limit_direction="both")
        .ffill()
        .bfill()
    )

    return dataframe

