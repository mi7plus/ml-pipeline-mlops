import pandas as pd
import pytest

from taxi_pipeline import config, data


def make_raw(**overrides) -> pd.DataFrame:
    base = {
        "tpep_pickup_datetime": pd.Timestamp("2024-01-15 10:00:00"),
        "tpep_dropoff_datetime": pd.Timestamp("2024-01-15 10:20:00"),
        "trip_distance": 3.0,
        "passenger_count": 1.0,
        "PULocationID": 100,
        "DOLocationID": 200,
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_clean_derives_duration_in_minutes():
    out = data.clean(make_raw(), month="2024-01")
    assert out[config.TARGET].iloc[0] == pytest.approx(20.0)


@pytest.mark.parametrize(
    "overrides",
    [
        # dropoff before pickup -> negative duration
        {"tpep_dropoff_datetime": pd.Timestamp("2024-01-15 09:00:00")},
        # meter left running
        {"tpep_dropoff_datetime": pd.Timestamp("2024-01-15 23:00:00")},
        # zero-distance GPS glitch
        {"trip_distance": 0.0},
        # implausible distance
        {"trip_distance": 500.0},
        {"passenger_count": None},
    ],
)
def test_clean_drops_data_faults(overrides):
    assert data.clean(make_raw(**overrides), month="2024-01").empty


def test_clean_drops_rows_outside_the_requested_month():
    stray = make_raw(
        tpep_pickup_datetime=pd.Timestamp("2023-12-30 10:00:00"),
        tpep_dropoff_datetime=pd.Timestamp("2023-12-30 10:20:00"),
    )
    assert data.clean(stray, month="2024-01").empty
    # ...but is kept when no month is asserted
    assert len(data.clean(stray)) == 1


def test_load_month_gives_a_clear_error_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="download_month"):
        data.load_month("1999-01")
