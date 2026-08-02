from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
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
REFERENCE_DATE = pd.Timestamp("2025-01-01")
RANDOM_STATE = 42


def create_catboost_features(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Create leakage-free features for CatBoost.

    CatBoost handles categorical features natively, so pickup,
    delivery, equipment, and route remain categorical strings.
    """

    frame = dataframe.copy()

    frame["date"] = pd.to_datetime(
        frame["date"],
        errors="coerce",
    )

    if frame["date"].isna().any():
        raise ValueError("Invalid date values were found.")

    # ---------------------------------------------------------
    # Calendar features
    # ---------------------------------------------------------
    frame["year"] = frame["date"].dt.year
    frame["month"] = frame["date"].dt.month
    frame["day"] = frame["date"].dt.day
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["day_of_year"] = frame["date"].dt.dayofyear

    frame["week_of_year"] = (
        frame["date"]
        .dt.isocalendar()
        .week
        .astype(int)
    )

    frame["quarter"] = frame["date"].dt.quarter

    frame["is_weekend"] = (
        frame["day_of_week"]
        .isin([5, 6])
        .astype(int)
    )

    frame["is_month_start"] = (
        frame["date"]
        .dt.is_month_start
        .astype(int)
    )

    frame["is_month_end"] = (
        frame["date"]
        .dt.is_month_end
        .astype(int)
    )

    frame["days_since_start"] = (
        frame["date"] - REFERENCE_DATE
    ).dt.days

    frame["month_sin"] = np.sin(
        2 * np.pi * frame["month"] / 12
    )

    frame["month_cos"] = np.cos(
        2 * np.pi * frame["month"] / 12
    )

    frame["day_of_week_sin"] = np.sin(
        2 * np.pi * frame["day_of_week"] / 7
    )

    frame["day_of_week_cos"] = np.cos(
        2 * np.pi * frame["day_of_week"] / 7
    )

    frame["day_of_year_sin"] = np.sin(
        2 * np.pi * frame["day_of_year"] / 365.25
    )

    frame["day_of_year_cos"] = np.cos(
        2 * np.pi * frame["day_of_year"] / 365.25
    )

    # ---------------------------------------------------------
    # Categorical route features
    # ---------------------------------------------------------
    frame["route"] = (
        frame["pickup"].astype(str)
        + "__TO__"
        + frame["delivery"].astype(str)
    )

    frame["route_equipment"] = (
        frame["route"]
        + "__"
        + frame["equipment"].astype(str)
    )

    # ---------------------------------------------------------
    # Geographic features
    # ---------------------------------------------------------
    frame["latitude_difference"] = (
        frame["delivery_lat"]
        - frame["pickup_lat"]
    )

    frame["longitude_difference"] = (
        frame["delivery_lon"]
        - frame["pickup_lon"]
    )

    frame["absolute_latitude_difference"] = (
        frame["latitude_difference"].abs()
    )

    frame["absolute_longitude_difference"] = (
        frame["longitude_difference"].abs()
    )

    frame["coordinate_displacement"] = np.sqrt(
        frame["latitude_difference"] ** 2
        + frame["longitude_difference"] ** 2
    )

    frame["distance_to_coordinate_ratio"] = (
        frame["distance"]
        / frame["coordinate_displacement"].replace(0, np.nan)
    )

    # ---------------------------------------------------------
    # Haversine distance
    # ---------------------------------------------------------
    earth_radius_miles = 3958.8

    pickup_lat_radians = np.radians(
        frame["pickup_lat"]
    )

    delivery_lat_radians = np.radians(
        frame["delivery_lat"]
    )

    latitude_delta = np.radians(
        frame["delivery_lat"]
        - frame["pickup_lat"]
    )

    longitude_delta = np.radians(
        frame["delivery_lon"]
        - frame["pickup_lon"]
    )

    haversine_value = (
        np.sin(latitude_delta / 2) ** 2
        + np.cos(pickup_lat_radians)
        * np.cos(delivery_lat_radians)
        * np.sin(longitude_delta / 2) ** 2
    )

    frame["haversine_distance"] = (
        2
        * earth_radius_miles
        * np.arcsin(
            np.sqrt(
                haversine_value.clip(0, 1)
            )
        )
    )

    frame["road_to_haversine_ratio"] = (
        frame["distance"]
        / frame["haversine_distance"].replace(0, np.nan)
    )

    frame["distance_minus_haversine"] = (
        frame["distance"]
        - frame["haversine_distance"]
    )

    # ---------------------------------------------------------
    # Freight interaction features
    # ---------------------------------------------------------
    frame["weight_per_mile"] = (
        frame["weight"]
        / frame["distance"].replace(0, np.nan)
    )

    frame["distance_weight_interaction"] = (
        frame["distance"]
        * frame["weight"]
    )

    frame["distance_market_interaction"] = (
        frame["distance"]
        * frame["market_index"]
    )

    frame["distance_quote_interaction"] = (
        frame["distance"]
        * frame["quote_signal"]
    )

    frame["market_quote_interaction"] = (
        frame["market_index"]
        * frame["quote_signal"]
    )

    frame["pricing_signal_interaction"] = (
        frame["distance"]
        * frame["market_index"]
        * frame["quote_signal"]
    )

    frame["distance_squared"] = (
        frame["distance"] ** 2
    )

    frame["distance_log"] = np.log1p(
        frame["distance"].clip(lower=0)
    )

    frame["weight_log"] = np.log1p(
        frame["weight"].clip(lower=0)
    )

    # ---------------------------------------------------------
    # Missing-value indicators
    # ---------------------------------------------------------
    frame["weight_missing"] = (
        frame["weight"].isna().astype(int)
    )

    frame["market_index_missing"] = (
        frame["market_index"].isna().astype(int)
    )

    # ---------------------------------------------------------
    # Remove non-model columns
    # ---------------------------------------------------------
    frame = frame.drop(
        columns=[
            "load_id",
            "date",
            TARGET_COLUMN,
        ],
        errors="ignore",
    )

    categorical_columns = [
        "pickup",
        "delivery",
        "equipment",
        "route",
        "route_equipment",
    ]

    # CatBoost requires categorical values to be strings.
    for column in categorical_columns:
        frame[column] = (
            frame[column]
            .fillna("missing")
            .astype(str)
        )

    # CatBoost can handle missing numeric values, but converting
    # unexpected values to NaN makes the behavior explicit.
    numeric_columns = [
        column
        for column in frame.columns
        if column not in categorical_columns
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    return frame, categorical_columns


def calculate_metrics(
    actual: pd.Series | np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual_values,
        predicted_values,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_values,
            predicted_values,
        )
    )

    r2 = r2_score(
        actual_values,
        predicted_values,
    )

    nonzero_mask = actual_values != 0

    mape = (
        np.mean(
            np.abs(
                (
                    actual_values[nonzero_mask]
                    - predicted_values[nonzero_mask]
                )
                / actual_values[nonzero_mask]
            )
        )
        * 100
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE": float(mape),
    }


def train_candidate(
    model_name: str,
    parameters: dict,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    categorical_columns: list[str],
    log_target: bool,
) -> tuple[np.ndarray, dict[str, float | str]]:
    model = CatBoostRegressor(
        **parameters
    )

    training_target = (
        np.log1p(y_train)
        if log_target
        else y_train
    )

    start_time = time.perf_counter()

    model.fit(
        x_train,
        training_target,
        cat_features=categorical_columns,
        verbose=False,
    )

    training_seconds = (
        time.perf_counter() - start_time
    )

    predictions = model.predict(
        x_validation
    )

    if log_target:
        predictions = np.expm1(predictions)

    predictions = np.maximum(
        predictions,
        0.01,
    )

    print(
        f"{model_name} completed in "
        f"{training_seconds:.2f} seconds"
    )

    return predictions, {
        "model": model_name,
        "training_seconds": training_seconds,
    }


def main() -> None:
    dataframe = pd.read_csv(
        DATA_DIR / "train_test.csv"
    )

    dataframe["date"] = pd.to_datetime(
        dataframe["date"],
        errors="coerce",
    )

    dataframe = dataframe.sort_values(
        ["date", "load_id"]
    ).reset_index(drop=True)

    training_data = dataframe[
        dataframe["date"] < VALIDATION_START_DATE
    ].copy()

    validation_data = dataframe[
        dataframe["date"] >= VALIDATION_START_DATE
    ].copy()

    x_train, categorical_columns = (
        create_catboost_features(training_data)
    )

    x_validation, validation_categories = (
        create_catboost_features(validation_data)
    )

    if categorical_columns != validation_categories:
        raise ValueError(
            "Categorical columns do not match."
        )

    if list(x_train.columns) != list(
        x_validation.columns
    ):
        raise ValueError(
            "Training and validation columns do not match."
        )

    y_train = training_data[TARGET_COLUMN]
    y_validation = validation_data[TARGET_COLUMN]

    print("=" * 82)
    print("CATBOOST TIME-BASED MODEL COMPARISON")
    print("=" * 82)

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
    print(f"Features:        {x_train.shape[1]}")
    print(
        f"Categorical:     {categorical_columns}"
    )

    candidates = [
        {
            "name": "CatBoost MAE depth 8",
            "parameters": {
                "iterations": 1000,
                "depth": 8,
                "learning_rate": 0.05,
                "loss_function": "MAE",
                "l2_leaf_reg": 5.0,
                "random_seed": RANDOM_STATE,
                "thread_count": -1,
                "allow_writing_files": False,
            },
            "log_target": False,
        },
        {
            "name": "CatBoost MAE depth 7",
            "parameters": {
                "iterations": 1200,
                "depth": 7,
                "learning_rate": 0.04,
                "loss_function": "MAE",
                "l2_leaf_reg": 5.0,
                "random_seed": RANDOM_STATE,
                "thread_count": -1,
                "allow_writing_files": False,
            },
            "log_target": False,
        },
        {
            "name": "CatBoost log target depth 8",
            "parameters": {
                "iterations": 1000,
                "depth": 8,
                "learning_rate": 0.05,
                "loss_function": "RMSE",
                "l2_leaf_reg": 5.0,
                "random_seed": RANDOM_STATE,
                "thread_count": -1,
                "allow_writing_files": False,
            },
            "log_target": True,
        },
    ]

    predictions_by_model: dict[str, np.ndarray] = {}
    result_rows: list[dict[str, float | str]] = []

    for candidate in candidates:
        predictions, training_info = train_candidate(
            model_name=candidate["name"],
            parameters=candidate["parameters"],
            x_train=x_train,
            y_train=y_train,
            x_validation=x_validation,
            categorical_columns=categorical_columns,
            log_target=candidate["log_target"],
        )

        metrics = calculate_metrics(
            y_validation,
            predictions,
        )

        predictions_by_model[
            candidate["name"]
        ] = predictions

        result_rows.append(
            {
                **training_info,
                **metrics,
            }
        )

    # ---------------------------------------------------------
    # Test blends between the best MAE model and log model
    # ---------------------------------------------------------
    mae_model_name = "CatBoost MAE depth 8"
    log_model_name = "CatBoost log target depth 8"

    mae_predictions = predictions_by_model[
        mae_model_name
    ]

    log_predictions = predictions_by_model[
        log_model_name
    ]

    blend_weights = [
        (0.90, 0.10),
        (0.80, 0.20),
        (0.70, 0.30),
        (0.60, 0.40),
    ]

    for mae_weight, log_weight in blend_weights:
        blended_predictions = (
            mae_weight * mae_predictions
            + log_weight * log_predictions
        )

        blend_name = (
            f"CatBoost blend {mae_weight:.2f} MAE + "
            f"{log_weight:.2f} log"
        )

        predictions_by_model[
            blend_name
        ] = blended_predictions

        blend_metrics = calculate_metrics(
            y_validation,
            blended_predictions,
        )

        result_rows.append(
            {
                "model": blend_name,
                "training_seconds": 0.0,
                **blend_metrics,
            }
        )

    results = pd.DataFrame(
        result_rows
    ).sort_values(
        ["MAE", "RMSE"],
        ascending=True,
    )

    print("=" * 82)
    print("CATBOOST MODEL RANKING")
    print("=" * 82)

    print(
        results.to_string(
            index=False,
            formatters={
                "MAE": lambda value: f"{value:,.2f}",
                "RMSE": lambda value: f"{value:,.2f}",
                "R2": lambda value: f"{value:.4f}",
                "MAPE": lambda value: f"{value:.2f}%",
                "training_seconds": lambda value: (
                    f"{value:.2f}"
                ),
            },
        )
    )

    previous_best_mae = 124.59
    best_result = results.iloc[0]
    best_mae = float(best_result["MAE"])

    improvement = (
        previous_best_mae - best_mae
    )

    improvement_percentage = (
        improvement / previous_best_mae
    ) * 100

    print("=" * 82)
    print("COMPARISON WITH PREVIOUS BEST")
    print(
        f"Previous best MAE: ${previous_best_mae:,.2f}"
    )
    print(f"New best MAE:      ${best_mae:,.2f}")
    print(f"Improvement:       ${improvement:,.2f}")
    print(
        f"Relative change:   "
        f"{improvement_percentage:.2f}%"
    )

    metrics_path = (
        REPORTS_DIR
        / "catboost_comparison_metrics.csv"
    )

    results.to_csv(
        metrics_path,
        index=False,
    )

    holdout_output = pd.DataFrame(
        {
            "load_id": validation_data["load_id"].values,
            "date": validation_data[
                "date"
            ].dt.strftime("%Y-%m-%d"),
            "actual_rate": y_validation.values,
        }
    )

    for name, predictions in predictions_by_model.items():
        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace(".", "")
            .replace("+", "plus")
        )

        holdout_output[safe_name] = predictions

    predictions_path = (
        REPORTS_DIR
        / "catboost_holdout_predictions.csv"
    )

    holdout_output.to_csv(
        predictions_path,
        index=False,
    )

    print("=" * 82)
    print(f"Saved metrics: {metrics_path}")
    print(
        f"Saved holdout predictions: "
        f"{predictions_path}"
    )
    print("=" * 82)
    print(
        "The final model will be selected only from "
        "the measured holdout results."
    )


if __name__ == "__main__":
    main()