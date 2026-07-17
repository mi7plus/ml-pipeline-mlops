"""Replay historical trips through the live API, then report what actually happened.

This is what makes the monitor demonstrable without waiting for the world to change.
Each replayed trip is POSTed to /predict exactly as a real request would be, and then
-- because we are replaying history and therefore already know the answer -- the true
duration is reported back to /outcome. That closes the loop the same way a dispatch
system would when a real trip ends.

The drift is **real, not injected**. Replaying 2020-04 through a model trained on
2020-01 reproduces the COVID shock as it actually occurred: PSI 0.64 on pickup zone,
and R2 collapsing from 0.849 to 0.348. Replaying 2024-02 reproduces something more
interesting -- an input distribution PSI calls calm while the model degrades ~30%.

    # the regime change: input drift fires, and performance craters
    python -m taxi_pipeline.replay --month 2020-04 --limit 2000

    # the silent rot: input drift stays quiet while the model is quietly wrong
    python -m taxi_pipeline.replay --month 2024-02 --limit 2000

The second command is the point of the project.
"""

from __future__ import annotations

import argparse
import logging
import random

import httpx2 as httpx
import pandas as pd

from taxi_pipeline import data, params

log = logging.getLogger(__name__)

DEFAULT_API = "http://localhost:8000"


def sample_month(month: str, limit: int, seed: int = 42) -> pd.DataFrame:
    """Take a random sample of one month's real, cleaned trips."""
    df = data.load_months([month])
    if limit < len(df):
        df = df.sample(limit, random_state=seed)
    return df


def replay(
    month: str,
    *,
    limit: int = 1000,
    api_url: str = DEFAULT_API,
    report_outcomes: bool = True,
    seed: int = 42,
) -> dict:
    random.seed(seed)
    trips = sample_month(month, limit, seed)
    log.info("replaying %d trips from %s against %s", len(trips), month, api_url)

    sent = failed = labelled = 0
    errors: dict[str, int] = {}

    with httpx.Client(base_url=api_url, timeout=30.0) as client:
        health = client.get("/health").json()
        if not health.get("model_loaded"):
            raise RuntimeError(f"API is not serving a model: {health}")
        log.info("API is serving model version %s", health.get("model_version"))

        for row in trips.itertuples():
            payload = {
                "pickup_datetime": row.tpep_pickup_datetime.isoformat(),
                "PULocationID": int(row.PULocationID),
                "DOLocationID": int(row.DOLocationID),
                "trip_distance": float(row.trip_distance),
                "passenger_count": (
                    None if pd.isna(row.passenger_count) else float(row.passenger_count)
                ),
            }
            response = client.post("/predict", json=payload)
            if response.status_code != 200:
                failed += 1
                key = f"{response.status_code}"
                errors[key] = errors.get(key, 0) + 1
                continue

            sent += 1
            body = response.json()
            prediction_id = body.get("prediction_id")

            # We are replaying history, so the outcome is already known. A live system
            # would call this minutes later, when the trip ends.
            if report_outcomes and prediction_id is not None:
                outcome = client.post(
                    "/outcome",
                    json={
                        "prediction_id": prediction_id,
                        "actual_duration_min": float(row.duration_min),
                    },
                )
                if outcome.status_code == 200:
                    labelled += 1

            if sent % 500 == 0:
                log.info("  %d sent", sent)

    log.info("replayed %s: %d predicted, %d labelled, %d rejected", month, sent, labelled, failed)
    if errors:
        log.info("  rejections by status: %s", errors)
    return {"month": month, "sent": sent, "labelled": labelled, "failed": failed, "errors": errors}


def main() -> None:
    p = params.load()
    parser = argparse.ArgumentParser(description="Replay a month of real trips through the API")
    parser.add_argument(
        "--month",
        default=p.drift_months[-1],
        help="e.g. 2020-04 (COVID shock) or 2024-02 (silent concept drift)",
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--api-url", default=DEFAULT_API)
    parser.add_argument(
        "--no-outcomes",
        action="store_true",
        help="predict only, withholding ground truth -- simulates a domain where labels lag",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    replay(
        args.month,
        limit=args.limit,
        api_url=args.api_url,
        report_outcomes=not args.no_outcomes,
    )


if __name__ == "__main__":
    main()
