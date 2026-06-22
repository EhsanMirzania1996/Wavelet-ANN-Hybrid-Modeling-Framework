from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wavelet_ann.config import ExperimentConfig
from wavelet_ann.pipeline import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a hybrid Wavelet-ANN regression model.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "Dataset.xlsx",
        help="Path to the Excel dataset.",
    )
    parser.add_argument(
        "--sheet",
        default="Data",
        help="Excel worksheet name.",
    )
    parser.add_argument(
        "--target",
        default="Evaporation_mm",
        help="Target column to predict.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Chronological test split fraction.",
    )
    parser.add_argument(
        "--lag-steps",
        type=int,
        default=4,
        help="Number of autoregressive target lags.",
    )
    parser.add_argument(
        "--wavelet-window",
        type=int,
        default=8,
        help="Rolling Haar wavelet window. Must be a power of two.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1200,
        help="Maximum number of training epochs.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.003,
        help="Adam learning rate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        data_path=args.data,
        sheet_name=args.sheet,
        target_column=args.target,
        test_size=args.test_size,
        lag_steps=args.lag_steps,
        wavelet_window=args.wavelet_window,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        random_seed=args.seed,
        output_dir=PROJECT_ROOT / "outputs",
    )
    run_experiment(config)


if __name__ == "__main__":
    main()

