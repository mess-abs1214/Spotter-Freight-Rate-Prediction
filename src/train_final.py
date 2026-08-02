from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"

FINAL_PREDICTIONS_PATH = (
    PROJECT_ROOT / "validation_predictions.csv"
)

FINAL_MODEL_PATH = (
    MODELS_DIR / "final_catboost_model.cbm"
)

MODEL_METADATA_PATH = (
    MODELS_DIR / "final_model_metadata.json"
)

TARGET_COLUMN = "posted_rate"
REFERENCE_DATE = pd.Timestamp("2025-01-01")
RANDOM_STATE = 42
EXPECTED_VALIDATION_ROWS = 12_000

CATEGORICAL_COLUMNS = [
    "pickup",
    "delivery",
    "equipment",
    "route",
    "route_equipment",
]

OPTIONAL_NUMERIC_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    dataset_name: str,
) -> None:
    """Raise an informative error if required columns are unavailable."""

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing required columns: "
            f"{missing_columns}"
        )


def build_city_coordinate_maps(
    training_data: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """
    Learn representative latitude and longitude values for each city.

    The December file omits coordinates, so its pickup and delivery
    coordinates are recovered from the labeled development data.
    """

    pickup_coordinates = (
        training_data.groupby(
            "pickup",
            observed=True,
        )[["pickup_lat", "pickup_lon"]]
        .median()
    )

    delivery_coordinates = (
        training_data.groupby(
            "delivery",
            observed=True,
        )[["delivery_lat", "delivery_lon"]]
        .median()
    )

    return {
        "pickup_lat": (
            pickup_coordinates["pickup_lat"].to_dict()
        ),
        "pickup_lon": (
            pickup_coordinates["pickup_lon"].to_dict()
        ),
        "delivery_lat": (
            delivery_coordinates["delivery_lat"].to_dict()
        ),
        "delivery_lon": (
            delivery_coordinates["delivery_lon"].to_dict()
        ),
    }


def prepare_missing_raw_inputs(
    dataframe: pd.DataFrame,
    training_data: pd.DataFrame,
    city_coordinate_maps: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """
    Add optional raw columns when a prediction dataset omits them.

    For the fixed December input:
    - city coordinates are recovered by city name;
    - market_index and quote_signal use training medians.

    The final 12,000-row validation set already contains these fields,
    so its supplied values are preserved.
    """

    frame = dataframe.copy()

    for column in OPTIONAL_NUMERIC_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan

    frame["pickup_lat"] = frame["pickup_lat"].fillna(
        frame["pickup"].map(
            city_coordinate_maps["pickup_lat"]
        )
    )

    frame["pickup_lon"] = frame["pickup_lon"].fillna(
        frame["pickup"].map(
            city_coordinate_maps["pickup_lon"]
        )
    )

    frame["delivery_lat"] = frame["delivery_lat"].fillna(
        frame["delivery"].map(
            city_coordinate_maps["delivery_lat"]
        )
    )

    frame["delivery_lon"] = frame["delivery_lon"].fillna(
        frame["delivery"].map(
            city_coordinate_maps["delivery_lon"]
        )
    )

    market_median = float(
        training_data["market_index"].median()
    )

    quote_median = float(
        training_data["quote_signal"].median()
    )

    frame["market_index"] = frame[
        "market_index"
    ].fillna(market_median)

    frame["quote_signal"] = frame[
        "quote_signal"
    ].fillna(quote_median)

    return frame


def create_catboost_features(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Create leakage-free final model features."""

    frame = dataframe.copy()

    required_columns = [
        "pickup",
        "delivery",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "equipment",
        "weight",
        "date",
        "market_index",
        "quote_signal",
    ]

    validate_required_columns(
        frame,
        required_columns,
        "Feature input",
    )

    numeric_raw_columns = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight",
        "market_index",
        "quote_signal",
    ]

    for column in numeric_raw_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    frame["date"] = pd.to_datetime(
        frame["date"],
        errors="coerce",
    )

    if frame["date"].isna().any():
        invalid_count = int(
            frame["date"].isna().sum()
        )

        raise ValueError(
            f"Found {invalid_count} invalid date values."
        )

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
        / frame["coordinate_displacement"].replace(
            0,
            np.nan,
        )
    )

    # Haversine distance in miles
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
        / frame["haversine_distance"].replace(
            0,
            np.nan,
        )
    )

    frame["distance_minus_haversine"] = (
        frame["distance"]
        - frame["haversine_distance"]
    )

    # ---------------------------------------------------------
    # Freight interactions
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
            "predicted_rate",
        ],
        errors="ignore",
    )

    for column in CATEGORICAL_COLUMNS:
        frame[column] = (
            frame[column]
            .fillna("missing")
            .astype(str)
        )

    numeric_columns = [
        column
        for column in frame.columns
        if column not in CATEGORICAL_COLUMNS
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    return frame


def validate_final_predictions(
    predictions: pd.DataFrame,
) -> None:
    """Validate the final submission file before saving."""

    expected_columns = [
        "load_id",
        "predicted_rate",
    ]

    if list(predictions.columns) != expected_columns:
        raise ValueError(
            "Final predictions must contain exactly: "
            "load_id,predicted_rate"
        )

    if len(predictions) != EXPECTED_VALIDATION_ROWS:
        raise ValueError(
            "Expected exactly "
            f"{EXPECTED_VALIDATION_ROWS:,} predictions, "
            f"but found {len(predictions):,}."
        )

    if predictions["load_id"].isna().any():
        raise ValueError(
            "Final predictions contain missing load IDs."
        )

    if predictions["load_id"].duplicated().any():
        raise ValueError(
            "Final predictions contain duplicate load IDs."
        )

    predicted_rate = pd.to_numeric(
        predictions["predicted_rate"],
        errors="coerce",
    )

    if predicted_rate.isna().any():
        raise ValueError(
            "Final predictions contain invalid rates."
        )

    if not np.isfinite(predicted_rate).all():
        raise ValueError(
            "Final predictions contain non-finite rates."
        )

    if (predicted_rate <= 0).any():
        raise ValueError(
            "Every predicted rate must be positive."
        )


def main() -> None:
    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # Load files
    # ---------------------------------------------------------
    training_data = pd.read_csv(TRAIN_PATH)
    validation_data = pd.read_csv(VALIDATION_PATH)
    template = pd.read_csv(TEMPLATE_PATH)
    december_data = pd.read_csv(DECEMBER_PATH)

    print("=" * 80)
    print("FINAL CATBOOST TRAINING AND PREDICTION")
    print("=" * 80)

    print(
        f"Labeled development rows: "
        f"{len(training_data):,}"
    )

    print(
        f"Final validation rows:     "
        f"{len(validation_data):,}"
    )

    print(
        f"December chart rows:       "
        f"{len(december_data):,}"
    )

    # ---------------------------------------------------------
    # Prepare omitted December raw values
    # ---------------------------------------------------------
    coordinate_maps = build_city_coordinate_maps(
        training_data
    )

    prepared_training = prepare_missing_raw_inputs(
        training_data,
        training_data,
        coordinate_maps,
    )

    prepared_validation = prepare_missing_raw_inputs(
        validation_data,
        training_data,
        coordinate_maps,
    )

    prepared_december = prepare_missing_raw_inputs(
        december_data,
        training_data,
        coordinate_maps,
    )

    # ---------------------------------------------------------
    # Build model matrices
    # ---------------------------------------------------------
    x_train = create_catboost_features(
        prepared_training
    )

    x_validation = create_catboost_features(
        prepared_validation
    )

    x_december = create_catboost_features(
        prepared_december
    )

    y_train = pd.to_numeric(
        training_data[TARGET_COLUMN],
        errors="raise",
    )

# ---------------------------------------------------------
# Validate and align prediction feature columns
# ---------------------------------------------------------
    training_columns = set(x_train.columns)
    validation_columns = set(x_validation.columns)
    december_columns = set(x_december.columns)

    if training_columns != validation_columns:
        missing_from_validation = sorted(
            training_columns - validation_columns
        )
        extra_in_validation = sorted(
            validation_columns - training_columns
        )

        raise ValueError(
            "Training and validation feature names differ.\n"
            f"Missing from validation: {missing_from_validation}\n"
            f"Extra in validation: {extra_in_validation}"
        )

    if training_columns != december_columns:
        missing_from_december = sorted(
            training_columns - december_columns
        )
        extra_in_december = sorted(
            december_columns - training_columns
        )

        raise ValueError(
            "Training and December feature names differ.\n"
            f"Missing from December: {missing_from_december}\n"
            f"Extra in December: {extra_in_december}"
        )

    # CatBoost requires prediction columns to appear in the same order
    # as the columns used during model training.
    x_validation = x_validation.reindex(
        columns=x_train.columns
    )

    x_december = x_december.reindex(
        columns=x_train.columns
    )

    print(
        "Feature alignment:          "
        "training, validation, and December columns match"
    )

    print(f"Final model features:      {x_train.shape[1]}")
    print(
        "Categorical features:      "
        f"{CATEGORICAL_COLUMNS}"
    )

    # ---------------------------------------------------------
    # Train the verified winning configuration
    # ---------------------------------------------------------
    final_model = CatBoostRegressor(
        iterations=1000,
        depth=8,
        learning_rate=0.05,
        loss_function="MAE",
        l2_leaf_reg=5.0,
        random_seed=RANDOM_STATE,
        thread_count=-1,
        allow_writing_files=False,
    )

    start_time = time.perf_counter()

    final_model.fit(
        x_train,
        y_train,
        cat_features=CATEGORICAL_COLUMNS,
        verbose=False,
    )

    training_seconds = (
        time.perf_counter() - start_time
    )

    print(
        f"Final model trained in "
        f"{training_seconds:.2f} seconds."
    )

    # ---------------------------------------------------------
    # Generate final validation predictions
    # ---------------------------------------------------------
    validation_predictions = final_model.predict(
        x_validation
    )

    validation_predictions = np.maximum(
        validation_predictions,
        0.01,
    )

    prediction_lookup = pd.DataFrame(
        {
            "load_id": validation_data[
                "load_id"
            ].astype(str),
            "predicted_rate": validation_predictions,
        }
    )

    # Use the official template order.
    final_predictions = (
        template[["load_id"]]
        .astype({"load_id": str})
        .merge(
            prediction_lookup,
            on="load_id",
            how="left",
            validate="one_to_one",
        )
    )

    validate_final_predictions(
        final_predictions
    )

    final_predictions["predicted_rate"] = (
        final_predictions["predicted_rate"]
        .round(2)
    )

    final_predictions.to_csv(
        FINAL_PREDICTIONS_PATH,
        index=False,
    )

    # ---------------------------------------------------------
    # Generate December chart predictions
    # ---------------------------------------------------------
    december_predictions = final_model.predict(
        x_december
    )

    december_predictions = np.maximum(
        december_predictions,
        0.01,
    )

    completed_december = december_data.copy()

    completed_december["predicted_rate"] = (
        december_predictions.round(2)
    )

    expected_december_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]

    completed_december = completed_december[
        expected_december_columns
    ]

    completed_december.to_csv(
        DECEMBER_PATH,
        index=False,
    )

    # ---------------------------------------------------------
    # Save model and metadata
    # ---------------------------------------------------------
    final_model.save_model(
        FINAL_MODEL_PATH
    )

    metadata = {
        "model": "CatBoostRegressor",
        "objective": "MAE",
        "iterations": 1000,
        "depth": 8,
        "learning_rate": 0.05,
        "l2_leaf_reg": 5.0,
        "random_seed": RANDOM_STATE,
        "training_rows": int(
            len(training_data)
        ),
        "feature_count": int(
            x_train.shape[1]
        ),
        "categorical_features": (
            CATEGORICAL_COLUMNS
        ),
        "time_holdout_mae": 120.05,
        "time_holdout_rmse": 637.67,
        "time_holdout_r2": 0.8254,
        "time_holdout_mape": 5.27,
        "training_seconds_full_data": (
            training_seconds
        ),
    }

    with MODEL_METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(
            metadata,
            metadata_file,
            indent=2,
        )

    print("=" * 80)
    print("FINAL OUTPUT SUMMARY")
    print("=" * 80)

    print(
        f"Created: {FINAL_PREDICTIONS_PATH}"
    )

    print(
        f"Rows:    {len(final_predictions):,}"
    )

    print(
        "Predicted-rate range: "
        f"${final_predictions['predicted_rate'].min():,.2f} "
        "to "
        f"${final_predictions['predicted_rate'].max():,.2f}"
    )

    print(
        f"Completed December file: {DECEMBER_PATH}"
    )

    print(
        "December-rate range: "
        f"${completed_december['predicted_rate'].min():,.2f} "
        "to "
        f"${completed_december['predicted_rate'].max():,.2f}"
    )

    print(
        f"Saved model: {FINAL_MODEL_PATH}"
    )

    print(
        f"Saved metadata: {MODEL_METADATA_PATH}"
    )

    print("=" * 80)
    print(
        "SUCCESS: Final model and prediction files "
        "were generated."
    )


if __name__ == "__main__":
    main()