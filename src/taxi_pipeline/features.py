"""Feature construction, kept deliberately thin.

Serving must reproduce these transforms exactly, so anything that can drift
between training and inference belongs here rather than inline in train.py.
"""

from __future__ import annotations

import pandas as pd

from taxi_pipeline import config


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pickup = df["tpep_pickup_datetime"]
    df["pickup_hour"] = pickup.dt.hour
    df["pickup_weekday"] = pickup.dt.weekday
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model matrix, columns ordered to match config.FEATURES.

    Everything is cast to float64, including the zone IDs and time parts that are
    naturally integers. This is a serving decision, not a modelling one: MLflow infers
    the signature from this frame and enforces it at inference, and an integer column
    rejects a float input. A JSON payload carrying `"PULocationID": 100.0` instead of
    `100` would then fail schema enforcement for no good reason -- integers also cannot
    carry NaN, so a single missing value would silently promote a column to float and
    break the same way. XGBoost treats every feature as float internally regardless, so
    declaring float64 up front costs nothing and removes the whole failure class.
    """
    df = add_time_features(df)
    return df[config.FEATURES].astype("float64")


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return build_features(df), df[config.TARGET]
