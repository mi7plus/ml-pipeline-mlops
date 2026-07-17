"""API tests.

These run without MLflow, Postgres, or Docker: the model is a stub and the prediction
log is disabled. Tests that need the whole stack up are tests that stop being run.
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from taxi_pipeline import api, config


class StubModel:
    """Returns a fixed prediction, and remembers what it was asked."""

    def __init__(self, value: float = 12.5) -> None:
        self.value = value
        self.last_X = None

    def predict(self, X):
        self.last_X = X
        return np.full(len(X), self.value)


VALID = {
    "pickup_datetime": "2020-01-15T09:30:00",
    "PULocationID": 140,
    "DOLocationID": 236,
    "trip_distance": 2.4,
    "passenger_count": 1,
}


@pytest.fixture
def stub() -> StubModel:
    return StubModel()


@pytest.fixture
def client(stub, monkeypatch) -> TestClient:
    """A client with a loaded stub model and no prediction log."""
    monkeypatch.setattr(api.state, "model", stub)
    monkeypatch.setattr(api.state, "version", "42")
    monkeypatch.setattr(api.state, "engine", None)
    return TestClient(api.app)


@pytest.fixture
def unloaded_client(monkeypatch) -> TestClient:
    monkeypatch.setattr(api.state, "model", None)
    monkeypatch.setattr(api.state, "version", None)
    monkeypatch.setattr(api.state, "engine", None)
    return TestClient(api.app)


def test_health_reports_ok_when_the_model_is_loaded(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "42"


def test_health_reports_degraded_rather_than_lying(unloaded_client):
    """A health check that says OK while unable to serve turns an outage into a silent one."""
    r = unloaded_client.get("/health")
    assert r.status_code == 200, "health must answer even when degraded, or it cannot be probed"
    assert r.json()["status"] == "degraded"
    assert r.json()["model_loaded"] is False


def test_predict_refuses_rather_than_guesses_when_no_model_is_loaded(unloaded_client):
    r = unloaded_client.post("/predict", json=VALID)
    assert r.status_code == 503
    assert "champion" in r.json()["detail"]


def test_predict_returns_a_prediction(client):
    body = client.post("/predict", json=VALID).json()
    assert body["predicted_duration_min"] == 12.5
    assert body["model_version"] == "42"


def test_predict_reports_when_the_log_is_disabled(client):
    """`logged` must reflect reality; monitoring silently not recording is its own outage."""
    assert client.post("/predict", json=VALID).json()["logged"] is False


def test_features_are_derived_server_side_in_the_training_order(client, stub):
    """The request carries a timestamp, never a pickup_hour.

    If clients computed features, training and serving would skew the first time either
    side changed its mind about what an "hour" means.
    """
    client.post("/predict", json=VALID)
    X = stub.last_X
    assert list(X.columns) == config.FEATURES
    assert X["pickup_hour"].iloc[0] == 9
    assert X["pickup_weekday"].iloc[0] == 2  # 2020-01-15 was a Wednesday


def test_every_feature_reaches_the_model_as_float64(client, stub):
    """Guards the fix for MLflow schema enforcement -- see features.build_features."""
    client.post("/predict", json=VALID)
    assert (stub.last_X.dtypes == "float64").all()


def test_a_float_zone_id_is_accepted(client):
    """`140.0` and `140` must behave identically; an int-typed signature would reject it."""
    payload = {**VALID, "PULocationID": 140.0}
    assert client.post("/predict", json=payload).status_code == 200


def test_missing_passenger_count_is_allowed(client, stub):
    """XGBoost handles NaN natively; the field is genuinely optional."""
    r = client.post("/predict", json={**VALID, "passenger_count": None})
    assert r.status_code == 200
    assert np.isnan(stub.last_X["passenger_count"].iloc[0])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trip_distance", -5),
        ("trip_distance", 0),
        ("PULocationID", 0),
        ("PULocationID", 999),
        ("DOLocationID", 999),
        ("passenger_count", 99),
    ],
)
def test_out_of_domain_requests_are_rejected(client, field, value):
    assert client.post("/predict", json={**VALID, field: value}).status_code == 422


@pytest.mark.parametrize("distance", [500.0, 0.01])
def test_distance_outside_the_training_range_is_rejected(client, distance):
    """The model has no basis for these; a confident number would be worse than refusing."""
    r = client.post("/predict", json={**VALID, "trip_distance": distance})
    assert r.status_code == 422
    assert "trained on" in r.json()["detail"]


def test_rejection_message_names_the_actual_bounds(client):
    detail = client.post("/predict", json={**VALID, "trip_distance": 500.0}).json()["detail"]
    assert str(config.MIN_DISTANCE_MI) in detail and str(config.MAX_DISTANCE_MI) in detail


def test_missing_required_field_is_rejected(client):
    assert client.post("/predict", json={"PULocationID": 140}).status_code == 422


def test_model_endpoint_describes_what_is_serving(client):
    body = client.get("/model").json()
    assert body["version"] == "42"
    assert body["features"] == config.FEATURES
    assert body["alias"] == config.CHAMPION_ALIAS


def test_model_endpoint_is_unavailable_without_a_model(unloaded_client):
    assert unloaded_client.get("/model").status_code == 503
