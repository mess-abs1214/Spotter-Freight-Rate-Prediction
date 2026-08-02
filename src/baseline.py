from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "posted_rate"
VALIDATION_START_DATE = pd.Timestamp("2025-09-01")


def calculate_metrics(
    actual: pd.Series | np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate regression evaluation metrics."""

    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual_array, predicted_array)

    rmse = np.sqrt(
        mean_squared_error(actual_array, predicted_array)
    )

    r2 = r2_score(actual_array, predicted_array)

    # Prevent division by zero when calculating percentage error.
    nonzero_mask = actual_array != 0

    mape = np.mean(
        np.abs(
            (
                actual_array[nonzero_mask]
                - predicted_array[nonzero_mask]
            )
            / actual_array[nonzero_mask]
        )
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
    }


def print_metrics(
    model_name: str,
    metrics: dict[str, float],
) -> None:
    """Display model metrics in a readable format."""

    print("-" * 72)
    print(model_name)
    print(f"MAE:  ${metrics['MAE']:,.2f}")
    print(f"RMSE: ${metrics['RMSE']:,.2f}")
    print(f"R²:    {metrics['R2']:.4f}")
    print(f"MAPE:  {metrics['MAPE']:.2f}%")


def main() -> None:
    # ---------------------------------------------------------
    # Load and validate the labeled development data
    # ---------------------------------------------------------
    data_path = DATA_DIR / "train_test.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Training data was not found: {data_path}"
        )

    dataframe = pd.read_csv(data_path)

    dataframe["date"] = pd.to_datetime(
        dataframe["date"],
        errors="coerce",
    )

    if dataframe["date"].isna().any():
        raise ValueError("Training data contains invalid dates.")

    if dataframe[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing values.")

    # Sort chronologically before splitting.
    dataframe = dataframe.sort_values(
        ["date", "load_id"]
    ).reset_index(drop=True)

    # ---------------------------------------------------------
    # Time-based holdout split
    # ---------------------------------------------------------
    training_data = dataframe[
        dataframe["date"] < VALIDATION_START_DATE
    ].copy()

    validation_data = dataframe[
        dataframe["date"] >= VALIDATION_START_DATE
    ].copy()

    if training_data.empty or validation_data.empty:
        raise ValueError(
            "The time-based split produced an empty partition."
        )

    print("=" * 72)
    print("TIME-BASED VALIDATION SPLIT")
    print("=" * 72)

    print(
        "Training range:   "
        f"{training_data['date'].min().date()} to "
        f"{training_data['date'].max().date()}"
    )

    print(
        "Validation range: "
        f"{validation_data['date'].min().date()} to "
        f"{validation_data['date'].max().date()}"
    )

    print(f"Training rows:   {len(training_data):,}")
    print(f"Validation rows: {len(validation_data):,}")

    y_train = training_data[TARGET_COLUMN]
    y_validation = validation_data[TARGET_COLUMN]

    results: list[dict[str, float | str]] = []

    # ---------------------------------------------------------
    # Baseline 1: Predict the training median for every load
    # ---------------------------------------------------------
    dummy_model = DummyRegressor(strategy="median")

    dummy_x_train = np.ones(
        shape=(len(training_data), 1)
    )

    dummy_x_validation = np.ones(
        shape=(len(validation_data), 1)
    )

    dummy_model.fit(dummy_x_train, y_train)

    dummy_predictions = dummy_model.predict(
        dummy_x_validation
    )

    dummy_metrics = calculate_metrics(
        y_validation,
        dummy_predictions,
    )

    print_metrics(
        "Baseline 1: Median-rate prediction",
        dummy_metrics,
    )

    results.append(
        {
            "model": "Median baseline",
            **dummy_metrics,
        }
    )

    # ---------------------------------------------------------
    # Baseline 2: Linear regression using distance only
    # ---------------------------------------------------------
    distance_model = LinearRegression()

    x_train_distance = training_data[["distance"]]
    x_validation_distance = validation_data[["distance"]]

    distance_model.fit(
        x_train_distance,
        y_train,
    )

    distance_predictions = distance_model.predict(
        x_validation_distance
    )

    # Freight rates must not be negative.
    distance_predictions = np.maximum(
        distance_predictions,
        0.01,
    )

    distance_metrics = calculate_metrics(
        y_validation,
        distance_predictions,
    )

    print_metrics(
        "Baseline 2: Distance-only linear regression",
        distance_metrics,
    )

    results.append(
        {
            "model": "Distance-only linear regression",
            **distance_metrics,
        }
    )

    print("-" * 72)
    print("DISTANCE-ONLY EQUATION")

    print(
        "Predicted rate = "
        f"{distance_model.intercept_:.4f} + "
        f"({distance_model.coef_[0]:.4f} × distance)"
    )

    # ---------------------------------------------------------
    # Save baseline results for the final report
    # ---------------------------------------------------------
    results_frame = pd.DataFrame(results)

    output_path = REPORTS_DIR / "baseline_metrics.csv"

    results_frame.to_csv(
        output_path,
        index=False,
    )

    print("=" * 72)
    print("BASELINE COMPARISON")
    print("=" * 72)

    print(
        results_frame.to_string(
            index=False,
            formatters={
                "MAE": lambda value: f"{value:,.2f}",
                "RMSE": lambda value: f"{value:,.2f}",
                "R2": lambda value: f"{value:.4f}",
                "MAPE": lambda value: f"{value:.2f}%",
            },
        )
    )

    print("=" * 72)
    print(f"Saved baseline results to: {output_path}")


if __name__ == "__main__":
    main()