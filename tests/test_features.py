import pandas as pd

from taxi_pipeline import config, features, train


def make_clean(n: int = 4) -> pd.DataFrame:
    # 2024-01-15 is a Monday (weekday 0).
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.date_range("2024-01-15 09:30", periods=n, freq="h"),
            "trip_distance": [1.0, 2.0, 3.0, 4.0][:n],
            "passenger_count": [1.0] * n,
            "PULocationID": [100] * n,
            "DOLocationID": [200] * n,
            config.TARGET: [10.0, 20.0, 30.0, 40.0][:n],
        }
    )


def test_build_features_returns_exactly_the_configured_columns_in_order():
    X = features.build_features(make_clean())
    assert list(X.columns) == config.FEATURES


def test_build_features_excludes_the_target():
    assert config.TARGET not in features.build_features(make_clean()).columns


def test_time_features_are_derived_from_pickup():
    X = features.build_features(make_clean())
    assert X["pickup_hour"].tolist() == [9, 10, 11, 12]
    assert X["pickup_weekday"].tolist() == [0, 0, 0, 0]


def test_no_fare_column_leaks_into_the_feature_set():
    leaky = {"fare_amount", "total_amount", "tip_amount", "tolls_amount", "payment_type"}
    assert leaky.isdisjoint(config.FEATURES)


def test_time_split_is_chronological_and_does_not_interleave():
    df = make_clean(4)
    train_df, test_df = train.time_split(df, holdout_frac=0.5)
    assert train_df["tpep_pickup_datetime"].max() < test_df["tpep_pickup_datetime"].min()
