-- Runs once, on first initialisation of the Postgres volume.
--
-- The prediction log lives in its own database rather than sharing MLflow's. MLflow
-- owns its schema and migrates it between versions; putting application tables in
-- there would mean an MLflow upgrade could touch our data.
CREATE DATABASE predictions;

\connect predictions

-- Every prediction the API serves, with the inputs that produced it.
--
-- This table is the substrate for Phase 5. Logging the *inputs* enables drift
-- detection; logging `actual_duration_min` once the trip ends enables performance
-- monitoring, which the EDA showed is the signal that actually matters -- input drift
-- alone is blind to the 22-39% degradation that concept drift causes.
CREATE TABLE prediction_log (
    id                     BIGSERIAL PRIMARY KEY,
    requested_at           TIMESTAMPTZ      NOT NULL DEFAULT now(),
    model_version          TEXT             NOT NULL,

    -- request inputs, exactly as received
    pickup_datetime        TIMESTAMP        NOT NULL,
    pu_location_id         INTEGER          NOT NULL,
    do_location_id         INTEGER          NOT NULL,
    trip_distance          DOUBLE PRECISION NOT NULL,
    passenger_count        DOUBLE PRECISION,

    predicted_duration_min DOUBLE PRECISION NOT NULL,

    -- Ground truth, backfilled when the trip completes. NULL means "not yet known"
    -- rather than "missing": the honest state of a label that arrives later.
    actual_duration_min    DOUBLE PRECISION
);

-- Phase 5 queries this by time window, both for drift and for performance.
CREATE INDEX idx_prediction_log_requested_at ON prediction_log (requested_at);

-- Partial index: scoring performance means finding rows that *have* a label, and in
-- steady state most rows will not.
CREATE INDEX idx_prediction_log_scored
    ON prediction_log (requested_at)
    WHERE actual_duration_min IS NOT NULL;
