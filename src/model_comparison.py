from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from features import create_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "posted_rate"
VALIDATION_START_DATE = pd.Timestamp("2025-09-01")
RANDOM_STATE = 42


def calculate_metrics(
    actual: pd.Series | np.ndarray,
    predicted: np.ndarray,
) -> dict[str, float]:
    """Calculate regression metrics."""

    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual_array, predicted_array)
    rmse = np.sqrt(
        mean_squared_error(actual_array, predicted_array)
    )
    r2 = r2_score(actual_array, predicted_array)

    nonzero_mask = actual_array != 0

    mape = (
        np.mean(
            np.abs(
                (
                    actual_array[nonzero_mask]
                    - predicted_array[nonzero_mask]
                )
                / actual_array[nonzero_mask]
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


def print_metrics(
    model_name: str,
    metrics: dict[str, float],
    training_seconds: float,
) -> None:
    """Print model performance."""

    print("-" * 78)
    print(model_name)
    print(f"Training time: {training_seconds:,.2f} seconds")
    print(f"MAE:           ${metrics['MAE']:,.2f}")
    print(f"RMSE:          ${metrics['RMSE']:,.2f}")
    print(f"R²:             {metrics['R2']:.4f}")
    print(f"MAPE:           {metrics['MAPE']:.2f}%")


def build_preprocessor(
    features: pd.DataFrame,
) -> ColumnTransformer:
    """Create preprocessing for numeric and categorical columns."""

    categorical_columns = features.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_columns = features.select_dtypes(
        exclude=["object", "category"]
    ).columns.tolist()

    print("=" * 78)
    print("MODEL INPUT")
    print(f"Numeric features:     {len(numeric_columns)}")
    print(f"Categorical features: {len(categorical_columns)}")
    print(f"Categorical columns:  {categorical_columns}")

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                ),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                ),
            ),
            (
                "encoder",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_validation: pd.DataFrame,
    y_validation: pd.Series,
    log_target: bool = False,
) -> tuple[
    dict[str, float | str],
    Pipeline,
    np.ndarray,
]:
    """Train and evaluate one model."""

    start_time = time.perf_counter()

    training_target = (
        np.log1p(y_train)
        if log_target
        else y_train
    )

    pipeline.fit(
        x_train,
        training_target,
    )

    training_seconds = time.perf_counter() - start_time

    predictions = pipeline.predict(x_validation)

    if log_target:
        predictions = np.expm1(predictions)

    predictions = np.maximum(predictions, 0.01)

    metrics = calculate_metrics(
        y_validation,
        predictions,
    )

    print_metrics(
        model_name,
        metrics,
        training_seconds,
    )

    result: dict[str, float | str] = {
        "model": model_name,
        **metrics,
        "training_seconds": training_seconds,
    }

    return result, pipeline, predictions


def main() -> None:
    # ---------------------------------------------------------
    # Load and split labeled data
    # ---------------------------------------------------------
    dataframe = pd.read_csv(
        DATA_DIR / "train_test.csv"
    )

    dataframe["date"] = pd.to_datetime(
        dataframe["date"],
        errors="coerce",
    )

    if dataframe["date"].isna().any():
        raise ValueError("Invalid dates found in training data.")

    dataframe = dataframe.sort_values(
        ["date", "load_id"]
    ).reset_index(drop=True)

    training_data = dataframe[
        dataframe["date"] < VALIDATION_START_DATE
    ].copy()

    validation_data = dataframe[
        dataframe["date"] >= VALIDATION_START_DATE
    ].copy()

    print("=" * 78)
    print("TIME-BASED MODEL COMPARISON")
    print("=" * 78)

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

    x_train = create_features(training_data)
    x_validation = create_features(validation_data)

    y_train = training_data[TARGET_COLUMN]
    y_validation = validation_data[TARGET_COLUMN]

    if list(x_train.columns) != list(x_validation.columns):
        raise ValueError(
            "Training and validation feature columns do not match."
        )

    # ---------------------------------------------------------
    # Define candidate models
    # ---------------------------------------------------------
    candidate_models = [
        {
            "name": "HistGradientBoosting - original target",
            "model": HistGradientBoostingRegressor(
                learning_rate=0.06,
                max_iter=350,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=30,
                random_state=RANDOM_STATE,
            ),
            "log_target": False,
        },
        {
            "name": "HistGradientBoosting - log target",
            "model": HistGradientBoostingRegressor(
                learning_rate=0.06,
                max_iter=350,
                max_leaf_nodes=31,
                min_samples_leaf=25,
                l2_regularization=1.0,
                early_stopping=True,
                validation_fraction=0.12,
                n_iter_no_change=30,
                random_state=RANDOM_STATE,
            ),
            "log_target": True,
        },
        {
            "name": "Extra Trees - original target",
            "model": ExtraTreesRegressor(
                n_estimators=300,
                max_features=0.85,
                min_samples_leaf=2,
                max_depth=None,
                bootstrap=False,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            "log_target": False,
        },
    ]

    results: list[dict[str, float | str]] = []
    trained_models: dict[str, Pipeline] = {}
    validation_predictions: dict[str, np.ndarray] = {}

    # ---------------------------------------------------------
    # Train and evaluate each model
    # ---------------------------------------------------------
    for candidate in candidate_models:
        preprocessor = build_preprocessor(x_train)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", candidate["model"]),
            ]
        )

        result, trained_pipeline, predictions = evaluate_model(
            model_name=str(candidate["name"]),
            pipeline=pipeline,
            x_train=x_train,
            y_train=y_train,
            x_validation=x_validation,
            y_validation=y_validation,
            log_target=bool(candidate["log_target"]),
        )

        results.append(result)

        trained_models[str(candidate["name"])] = (
            trained_pipeline
        )

        validation_predictions[str(candidate["name"])] = (
            predictions
        )

    # ---------------------------------------------------------
    # Optional blend of the two strongest models by MAE
    # ---------------------------------------------------------
    ranked_results = sorted(
        results,
        key=lambda item: float(item["MAE"]),
    )

    best_name = str(ranked_results[0]["model"])
    second_name = str(ranked_results[1]["model"])

    blended_predictions = (
        0.65 * validation_predictions[best_name]
        + 0.35 * validation_predictions[second_name]
    )

    blend_metrics = calculate_metrics(
        y_validation,
        blended_predictions,
    )

    print_metrics(
        f"Blend: 65% {best_name} + 35% {second_name}",
        blend_metrics,
        training_seconds=0.0,
    )

    blend_name = (
        f"Blend: 65% {best_name} + 35% {second_name}"
    )

    results.append(
        {
            "model": blend_name,
            **blend_metrics,
            "training_seconds": 0.0,
        }
    )

    # ---------------------------------------------------------
    # Save results and holdout predictions
    # ---------------------------------------------------------
    results_frame = pd.DataFrame(results).sort_values(
        ["MAE", "RMSE"],
        ascending=True,
    )

    metrics_path = (
        REPORTS_DIR / "model_comparison_metrics.csv"
    )

    results_frame.to_csv(
        metrics_path,
        index=False,
    )

    predictions_frame = pd.DataFrame(
        {
            "load_id": validation_data["load_id"].values,
            "date": validation_data["date"].dt.strftime(
                "%Y-%m-%d"
            ),
            "actual_rate": y_validation.values,
        }
    )

    for model_name, predictions in validation_predictions.items():
        safe_column_name = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "")
        )

        predictions_frame[safe_column_name] = predictions

    predictions_frame["blend_prediction"] = (
        blended_predictions
    )

    holdout_path = (
        REPORTS_DIR / "time_holdout_predictions.csv"
    )

    predictions_frame.to_csv(
        holdout_path,
        index=False,
    )

    # Save individual trained pipelines.
    for model_name, trained_pipeline in trained_models.items():
        safe_filename = (
            model_name.lower()
            .replace(" ", "_")
            .replace("-", "")
        )

        joblib.dump(
            trained_pipeline,
            MODELS_DIR / f"{safe_filename}.joblib",
        )

    print("=" * 78)
    print("MODEL RANKING")
    print("=" * 78)

    print(
        results_frame.to_string(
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

    print("=" * 78)
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved holdout predictions: {holdout_path}")
    print(f"Saved trained models in: {MODELS_DIR}")
    print("=" * 78)
    print(
        "Important: The final model has not been selected yet. "
        "We will inspect these metrics first."
    )


if __name__ == "__main__":
    main()