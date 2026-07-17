"""The prediction log.

Writes are best-effort: a logging failure must never fail a prediction the model
already computed successfully. Monitoring is important, but it is not more important
than the request the user actually made.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime

import pandas as pd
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
    select,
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
) -> int | None:
    """Log one prediction. Returns its id, or None if it was not written.

    The id is what lets the caller close the loop later: when the trip completes and
    the true duration is known, `record_outcome` attaches it to this row. Without an
    identifier the only way back to a prediction is fuzzy-matching its inputs, which
    silently mis-attributes ground truth whenever two identical trips are quoted.

    Swallows database errors by design -- see the module docstring. The failure is
    logged loudly, because silently losing the monitoring substrate would be its own
    kind of outage.
    """
    if engine is None:
        return None
    try:
        with engine.begin() as conn:
            result = conn.execute(
                prediction_log.insert()
                .values(
                    model_version=model_version,
                    pickup_datetime=pickup_datetime,
                    pu_location_id=pu_location_id,
                    do_location_id=do_location_id,
                    trip_distance=trip_distance,
                    passenger_count=passenger_count,
                    predicted_duration_min=predicted_duration_min,
                )
                .returning(prediction_log.c.id)
            )
            return int(result.scalar_one())
    except SQLAlchemyError:
        log.exception("failed to log prediction; serving the response anyway")
        return None


def record_outcome(engine: Engine | None, prediction_id: int, actual_duration_min: float) -> bool:
    """Attach ground truth to a logged prediction.

    This is the step that makes performance monitoring possible at all. Unlike
    `record`, a failure here is *not* swallowed: nothing downstream depends on this
    call returning, and a caller backfilling labels needs to know they did not land.
    """
    if engine is None:
        return False
    with engine.begin() as conn:
        result = conn.execute(
            prediction_log.update()
            .where(prediction_log.c.id == prediction_id)
            .values(actual_duration_min=actual_duration_min)
        )
    return result.rowcount == 1


def fetch_window(
    engine: Engine,
    *,
    since: datetime | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Read logged predictions, most recent first.

    Returns the raw request inputs alongside prediction and outcome, because the
    monitor needs both: the inputs drive drift detection, the outcomes drive
    performance.
    """
    query = select(prediction_log)
    if since is not None:
        query = query.where(prediction_log.c.requested_at >= since)
    query = query.order_by(prediction_log.c.requested_at.desc())
    if limit is not None:
        query = query.limit(limit)
    with engine.connect() as conn:
        return pd.read_sql(query, conn)
