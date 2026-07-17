"""Fetching and cleaning NYC TLC yellow taxi trip records."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import pandas as pd

from taxi_pipeline import config

log = logging.getLogger(__name__)


def raw_path(month: str) -> Path:
    return config.RAW_DIR / f"yellow_tripdata_{month}.parquet"


def download_month(month: str, *, overwrite: bool = False) -> Path:
    """Download one month of trip records, e.g. month="2024-01"."""
    dest = raw_path(month)
    if dest.exists() and not overwrite:
        log.info("%s already present, skipping download", dest.name)
        return dest

    url = f"{config.TLC_BASE_URL}/yellow_tripdata_{month}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s", url)

    # Write to a temp name first so an interrupted download can't leave a
    # truncated file that later looks cached and valid.
    tmp = dest.with_suffix(".parquet.part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def load_month(month: str) -> pd.DataFrame:
    path = raw_path(month)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run download_month({month!r}) first")
    return pd.read_parquet(path, columns=config.RAW_COLUMNS)


def clean(df: pd.DataFrame, *, month: str | None = None) -> pd.DataFrame:
    """Derive the target and drop rows that are data faults rather than real trips."""
    df = df.copy()
    df[config.TARGET] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0

    keep = (
        df[config.TARGET].between(config.MIN_DURATION_MIN, config.MAX_DURATION_MIN)
        & df["trip_distance"].between(config.MIN_DISTANCE_MI, config.MAX_DISTANCE_MI)
        & df["passenger_count"].notna()
    )

    # TLC files carry a few stray records timestamped outside their own month;
    # they would quietly pollute a time-based split.
    if month is not None:
        period = df["tpep_pickup_datetime"].dt.to_period("M")
        keep &= period == pd.Period(month, freq="M")

    cleaned = df[keep].reset_index(drop=True)
    log.info(
        "%s: kept %d/%d rows (%.1f%%)",
        month or "data",
        len(cleaned),
        len(df),
        100.0 * len(cleaned) / len(df) if len(df) else 0.0,
    )
    return cleaned


def load_months(months: list[str], *, download: bool = True) -> pd.DataFrame:
    frames = []
    for month in months:
        if download:
            download_month(month)
        frames.append(clean(load_month(month), month=month))
    return pd.concat(frames, ignore_index=True)
