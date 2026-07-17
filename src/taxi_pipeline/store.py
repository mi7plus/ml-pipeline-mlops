"""The prediction log.

Writes are best-effort: a logging failure must never fail a prediction the model
already computed successfully. Monitoring is important, but it is not more important
than the request the user actually made.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    func,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

log = logging.getLogger(__name__)

metadata = MetaData()

prediction_log = Table(
    "prediction_log",
    metadata,
    Column("id", BigInteger, primary_key=True),
    Column("requested_at", DateTime(timezone=True), server_default=func.now()),
    Column("model_version", String, nullable=False),
    Column("pickup_datetime", DateTime, nullable=False),
    Column("pu_location_id", Integer, nullable=False),
    Column("do_location_id", Integer, nullable=False),
    Column("trip_distance", Float, nullable=False),
    Column("passenger_count", Float),
    Column("predicted_duration_min", Float, nullable=False),
    Column("actual_duration_min", Float),
)


def database_url() -> str | None:
    return os.environ.get("PREDICTIONS_DATABASE_URL")


def make_engine(url: str | None = None) -> Engine | None:
    """Build the engine, or None if no database is configured.

    Returning None rather than raising is deliberate: the API must be runnable without
    a prediction log (in tests, or on a laptop), just with monitoring switched off.
    """
    url = url or database_url()
    if not url:
        log.warning("PREDICTIONS_DATABASE_URL unset; predictions will not be logged")
        return None
    # pool_pre_ping: the database may restart independently of the API, and a stale
    # pooled connection would otherwise surface as a failed request.
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5)


def record(
    engine: Engine | None,
    *,
    model_version: str,
    pickup_datetime: datetime,
    pu_location_id: int,
    do_location_id: int,
    trip_distance: float,
    passenger_count: float | None,
    predicted_duration_min: float,
) -> bool:
    """Log one prediction. Returns whether it was written.

    Swallows database errors by design -- see the module docstring. The failure is
    logged loudly, because silently losing the monitoring substrate would be its own
    kind of outage.
    """
    if engine is None:
        return False
    try:
        with engine.begin() as conn:
            conn.execute(
                prediction_log.insert().values(
                    model_version=model_version,
                    pickup_datetime=pickup_datetime,
                    pu_location_id=pu_location_id,
                    do_location_id=do_location_id,
                    trip_distance=trip_distance,
                    passenger_count=passenger_count,
                    predicted_duration_min=predicted_duration_min,
                )
            )
        return True
    except SQLAlchemyError:
        log.exception("failed to log prediction; serving the response anyway")
        return False
