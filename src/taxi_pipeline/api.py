"""FastAPI service for trip-duration prediction.

Two decisions shape this module.

**Features are derived server-side, by the same code that trained the model.** The
request carries a pickup timestamp, not a `pickup_hour`. If clients computed features
themselves, training and serving would drift apart the first time either side changed
its mind about what "hour" means -- the classic training/serving skew, which produces a
model that scores well offline and quietly wrong in production. `features.build_features`
is imported, not reimplemented.

**Input validation mirrors the training distribution.** The bounds in config.py were
derived in notebooks/01_eda.ipynb from what the data actually contains. A request
outside them is one the model has no basis to answer, and returning a confident number
anyway would be worse than refusing.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any

import mlflow
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from taxi_pipeline import config, features, store, tracking

log = logging.getLogger(__name__)


class TripRequest(BaseModel):
    """One trip to be quoted.

    Bounds come from config.py, which the EDA derived from the training distribution.
    """

    pickup_datetime: datetime = Field(
        description="When the trip starts. Time-of-day and day-of-week are derived from this.",
    )
    PULocationID: int = Field(ge=1, le=265, description="TLC pickup zone")
    DOLocationID: int = Field(ge=1, le=265, description="TLC dropoff zone")
    trip_distance: float = Field(
        gt=0,
        description="Planned route distance in miles, as known at quote time.",
    )
    passenger_count: float | None = Field(
        default=None,
        ge=0,
        le=9,
        description="Optional; the model handles a missing value natively.",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "pickup_datetime": "2020-01-15T09:30:00",
                    "PULocationID": 140,
                    "DOLocationID": 236,
                    "trip_distance": 2.4,
                    "passenger_count": 1,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    predicted_duration_min: float
    model_version: str
    logged: bool = Field(description="Whether this prediction reached the monitoring log.")
    prediction_id: int | None = Field(
        default=None,
        description="Identifier for reporting the true duration later, via POST /outcome.",
    )


class OutcomeRequest(BaseModel):
    """Ground truth for a prediction, reported once the trip has finished."""

    prediction_id: int = Field(ge=1, description="The id returned by POST /predict.")
    actual_duration_min: float = Field(
        gt=0,
        le=1440,
        description="How long the trip actually took, in minutes.",
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    prediction_log: bool


class ModelState:
    """Holds the loaded champion. Populated once at startup."""

    def __init__(self) -> None:
        self.model: Any | None = None
        self.version: str | None = None
        self.engine = None

    def load(self) -> None:
        from mlflow.tracking import MlflowClient

        uri = f"models:/{config.REGISTERED_MODEL}@{config.CHAMPION_ALIAS}"
        self.model = mlflow.xgboost.load_model(uri)
        self.version = (
            MlflowClient()
            .get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS)
            .version
        )
        log.info("loaded %s -> version %s", uri, self.version)


state = ModelState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Everything here is inside the try, deliberately. Each of these touches a service
    # that can be down independently of this one -- MLflow, Postgres -- and none of
    # them is a reason to refuse to boot. A container that exits on startup gives an
    # orchestrator nothing to probe and no way to show *why* it is down; one that boots
    # and reports degraded is diagnosable from /health. An earlier version of this
    # function had setup() outside the try and crash-looped when MLflow rejected the
    # Host header, which is exactly the failure this design exists to avoid.
    try:
        tracking.setup()
    except Exception:
        log.exception("MLflow tracking setup failed; continuing in degraded state")
    try:
        state.engine = store.make_engine()
    except Exception:
        log.exception("prediction log unavailable; continuing without it")
    try:
        state.load()
    except Exception:
        log.exception("could not load the champion model; starting in degraded state")
    yield


app = FastAPI(
    title="taxi-duration",
    version="0.1.0",
    summary="Predicts NYC yellow taxi trip duration in minutes.",
    lifespan=lifespan,
)


def require_model() -> ModelState:
    if state.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"no model loaded: nothing is registered as "
                f"{config.REGISTERED_MODEL}@{config.CHAMPION_ALIAS}, or MLflow is unreachable"
            ),
        )
    return state


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness and readiness.

    Reports 200 only when the model is actually loaded. A health check that returns OK
    while the service cannot serve is worse than none: it turns a visible outage into a
    silent one.
    """
    ok = state.model is not None
    return HealthResponse(
        status="ok" if ok else "degraded",
        model_loaded=ok,
        model_version=state.version,
        prediction_log=state.engine is not None,
    )


@app.post("/reload")
def reload_model() -> dict[str, Any]:
    """Re-read the champion from the registry.

    Without this the loop does not close: Phase 5 retrains and promotes a new champion,
    but a server that resolved the alias once at startup would serve the old model
    forever. The alternative is restarting the container on every promotion, which
    drops in-flight requests to pick up a model that is only *sometimes* better.

    Deliberately not on a timer. A model swapping under load at an unpredictable moment
    is hard to correlate with a change in output; an explicit call is a thing you can
    point at in an incident review. In a real deployment this would sit behind auth --
    it is unauthenticated here because the whole stack is bound to localhost.
    """
    previous = state.version
    try:
        state.load()
    except Exception as exc:
        log.exception("reload failed; keeping the previously loaded model")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"reload failed, still serving version {previous}: {exc}",
        ) from exc
    return {"previous_version": previous, "current_version": state.version}


@app.get("/model")
def model_info(s: Annotated[ModelState, Depends(require_model)]) -> dict[str, Any]:
    return {
        "registered_model": config.REGISTERED_MODEL,
        "alias": config.CHAMPION_ALIAS,
        "version": s.version,
        "features": config.FEATURES,
        "target": config.TARGET,
        "tracking_uri": tracking.tracking_uri(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(
    trip: TripRequest,
    s: Annotated[ModelState, Depends(require_model)],
) -> PredictionResponse:
    if not (config.MIN_DISTANCE_MI <= trip.trip_distance <= config.MAX_DISTANCE_MI):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"trip_distance {trip.trip_distance} is outside the range the model was "
                f"trained on ({config.MIN_DISTANCE_MI}-{config.MAX_DISTANCE_MI} miles)"
            ),
        )

    # Same transform as training. See the module docstring.
    raw = pd.DataFrame(
        [
            {
                "tpep_pickup_datetime": pd.Timestamp(trip.pickup_datetime),
                "trip_distance": trip.trip_distance,
                "passenger_count": trip.passenger_count,
                "PULocationID": trip.PULocationID,
                "DOLocationID": trip.DOLocationID,
            }
        ]
    )
    X = features.build_features(raw)
    predicted = float(s.model.predict(X)[0])

    prediction_id = store.record(
        s.engine,
        model_version=s.version or "unknown",
        pickup_datetime=trip.pickup_datetime,
        pu_location_id=trip.PULocationID,
        do_location_id=trip.DOLocationID,
        trip_distance=trip.trip_distance,
        passenger_count=trip.passenger_count,
        predicted_duration_min=predicted,
    )

    return PredictionResponse(
        predicted_duration_min=round(predicted, 2),
        model_version=s.version or "unknown",
        logged=prediction_id is not None,
        prediction_id=prediction_id,
    )


@app.post("/outcome")
def report_outcome(outcome: OutcomeRequest) -> dict[str, Any]:
    """Report how long a trip actually took.

    This is what closes the loop. Input drift can be computed from requests alone, but
    the EDA (notebooks/01_eda.ipynb section 8) showed input drift is blind to the
    degradation that actually matters here -- 22-39% MAE loss while PSI sits at 0.005.
    Detecting that needs ground truth, and ground truth only exists if something
    reports it. In this domain the trip ends minutes later, so a dispatch system would
    call this; in a domain where labels take months, this endpoint is where the delay
    would become visible.
    """
    if state.engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="no prediction log configured; outcomes cannot be recorded",
        )
    try:
        updated = store.record_outcome(
            state.engine, outcome.prediction_id, outcome.actual_duration_min
        )
    except Exception as exc:
        log.exception("failed to record outcome for prediction %s", outcome.prediction_id)
        raise HTTPException(status_code=500, detail="could not record outcome") from exc

    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"no prediction with id {outcome.prediction_id}",
        )
    return {"prediction_id": outcome.prediction_id, "recorded": True}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    """Never leak internals to a caller."""
    log.exception("unhandled error on %s", request.url.path)
    raise HTTPException(status_code=500, detail="internal error")
