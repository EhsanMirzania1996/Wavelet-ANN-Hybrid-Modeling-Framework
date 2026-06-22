# Wavelet-ANN Modeling Framework

A professional, self-contained machine learning framework for hybridizing a feedforward artificial neural network (ANN) with Haar wavelet features for regression on time-ordered environmental data.

## Project highlights

- Loads the provided Excel dataset directly.
- Builds a hybrid feature space using:
  - current numeric predictors,
  - cyclical month encoding,
  - autoregressive target lags,
  - rolling Haar wavelet coefficients.
- Trains a NumPy-based ANN with Adam optimization and early stopping.
- Uses a chronological train/test split for realistic evaluation.
- Prints training and testing metrics and saves artifacts for GitHub-ready reporting.

## Project structure

```text
wavelet_ann_framework/
|-- data/
|   `-- Dataset.xlsx
|-- outputs/
|-- src/
|   `-- wavelet_ann/
|       |-- __init__.py
|       |-- config.py
|       |-- data.py
|       |-- features.py
|       |-- metrics.py
|       |-- model.py
|       `-- pipeline.py
|-- run_model.py
|-- requirements.txt
`-- README.md
```

## Default modeling assumption

The framework defaults to predicting `Evaporation_mm`, because it is the most natural response variable in the supplied dataset. You can change the target at runtime with a command-line argument.

## How to run this framework

1. Open a terminal inside the `wavelet_ann_framework` folder.
2. Install the required packages:

```bash
python -m pip install -r requirements.txt
```

3. Run the model with the default target variable `Evaporation_mm`:

```bash
python run_model.py
```

4. If you want to predict another column, specify it with `--target`:

```bash
python run_model.py --target Rainfall_mm
```

5. If needed, you can also adjust the main experiment settings such as epochs, lag steps, wavelet window, and test size:

```bash
python run_model.py --epochs 1600 --wavelet-window 8 --lag-steps 4 --test-size 0.2
```

After the run finishes, the framework prints the training and testing results in the terminal and saves all prediction files, evaluation summaries, and plots in the `outputs/` folder.

## Generated outputs

After execution, the framework writes the following files into `outputs/`:

- `metrics_summary.csv`
- `metrics_summary.txt`
- `experiment_summary.json`
- `all_predictions.csv`
- `train_predictions.csv`
- `test_predictions.csv`
- `loss_curve.png`
- `predictions_over_time.png`
- `parity_plot.png`

## Example run on the provided dataset

Default configuration evaluated on `Evaporation_mm` produced the following results on June 9, 2026:

| Partition | MAE | RMSE | R2 | MAPE (%) | sMAPE (%) | Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 4.844788 | 6.853022 | 0.970581 | 21.208899 | 17.344623 | 0.943424 |
| Test | 9.347927 | 11.738647 | 0.927299 | 33.592778 | 29.818258 | -2.931982 |

## Evaluation criteria

The framework reports:

- `MAE`
- `RMSE`
- `R2`
- `MAPE (%)`
- `sMAPE (%)`
- `Bias`

## Notes

- The train/test split is chronological, not random.
- A validation segment is taken from the training block for early stopping.
- The wavelet transform uses a rolling Haar decomposition on fixed-length windows, which keeps the implementation lightweight and dependency-free.
