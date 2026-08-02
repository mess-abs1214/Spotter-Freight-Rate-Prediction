from __future__ import annotations

import numpy as np
import pandas as pd


TARGET_COLUMN = "posted_rate"
ID_COLUMN = "load_id"

# These columns exist in the training and final validation datasets,
# but some are unavailable in the fixed December input file.
OPTIONAL_NUMERIC_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "quote_signal",
]


def create_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Create model-ready features from raw freight-load data.

    This function supports:
    - train_test.csv
    - validation.csv
    - december_chart_inputs.csv

    Missing optional raw columns are created with NaN values so that
    all datasets produce the same engineered feature structure.
    """

    frame = dataframe.copy()

    # ---------------------------------------------------------
    # Required-column validation
    # ---------------------------------------------------------
    required_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
    ]

    missing_required = [
        column
        for column in required_columns
        if column not in frame.columns
    ]

    if missing_required:
        raise ValueError(
            "Dataset is missing required columns: "
            f"{missing_required}"
        )

    # ---------------------------------------------------------
    # Add unavailable optional columns
    # ---------------------------------------------------------
    for column in OPTIONAL_NUMERIC_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan

    # Convert expected numeric columns safely.
    numeric_columns = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight",
        "market_index",
        "quote_signal",
    ]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    # ---------------------------------------------------------
    # Date conversion
    # ---------------------------------------------------------
    frame["date"] = pd.to_datetime(
        frame["date"],
        errors="coerce",
    )

    if frame["date"].isna().any():
        invalid_dates = int(frame["date"].isna().sum())

        raise ValueError(
            f"Found {invalid_dates} invalid date values."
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

    reference_date = pd.Timestamp("2025-01-01")

    frame["days_since_start"] = (
        frame["date"] - reference_date
    ).dt.days

    # ---------------------------------------------------------
    # Cyclical calendar encodings
    # ---------------------------------------------------------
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
    # Route features
    # ---------------------------------------------------------
    frame["route"] = (
        frame["pickup"].astype(str)
        + "__TO__"
        + frame["delivery"].astype(str)
    )

    frame["reverse_route"] = (
        frame["delivery"].astype(str)
        + "__TO__"
        + frame["pickup"].astype(str)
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
    # Freight and pricing features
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

    # ---------------------------------------------------------
    # Nonlinear transformations
    # ---------------------------------------------------------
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
    # Remove non-feature columns
    # ---------------------------------------------------------
    columns_to_drop = [
        column
        for column in [
            ID_COLUMN,
            TARGET_COLUMN,
            "predicted_rate",
            "date",
        ]
        if column in frame.columns
    ]

    frame = frame.drop(columns=columns_to_drop)

    return frame