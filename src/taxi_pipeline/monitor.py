"""The monitor: two signals, doing two different jobs.

This module is where notebooks/01_eda.ipynb section 8 becomes architecture.

The project was specified to build an input-drift monitor. The EDA showed that such a
monitor, on this data, would sit silent while the model degraded 22-39% -- because the
inputs hold still while the input-to-target mapping moves. Input drift catches the
regime change it is built for (COVID: PSI 0.64) and misses the slow rot entirely. The
slow rot is the case that actually happens.

So there are two signals:

    input drift      no ground truth needed, fires instantly, catches regime change
                     -> EARLY WARNING. Never the trigger: it is blind to concept drift.

    live performance ground truth needed, lags by however long a label takes, catches
                     everything that actually harms predictions
                     -> THE RETRAINING TRIGGER.

The asymmetry matters. Drift firing means "look at this". Performance degrading means
"the model is measurably worse than when it shipped". Only the second is grounds for
replacing a model, because only the second is evidence of harm.

This domain is unusually lucky: a trip ends minutes later, so ground truth is nearly
immediate. Where labels take months, performance monitoring lags badly and input drift
is all you have early -- which is *why* teams reach for it and inherit this blind spot.
The right response there is to know it is a leading indicator with a known failure mode,
not to mistake it for a verdict.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from taxi_pipeline import config, drift, features, params, store, tracking

log = logging.getLogger(__name__)

# Zone ids are labels, not quantities; hour and weekday are cyclical and small-domain.
# All four are compared as categories rather than quantile-binned.
CATEGORICAL_FEATURES = {"PULocationID", "DOLocationID", "pickup_hour", "pickup_weekday"}

ARTIFACT_DOWNLOAD_ATTEMPTS = 3

# Maps prediction_log columns back onto training feature names.
LOG_TO_FEATURE = {
    "trip_distance": "trip_distance",
    "passenger_count": "passenger_count",
    "pu_location_id": "PULocationID",
    "do_location_id": "DOLocationID",
}


@dataclass
class PerformanceReport:
    labelled_predictions: int
    live_mae: float | None
    baseline_mae: float | None
    degradation_pct: float | None
    degraded: bool
    reason: str


class DriftStatus(StrEnum):
    """Why a drift report says what it says.

    The distinction between COMPUTED-and-found-nothing and COULD-NOT-COMPUTE is the
    whole point of this enum. Collapsing them into a bare `detected: bool` means a
    monitor that failed to fetch its reference reports "no drift", which reads as
    reassurance and is a lie. That is precisely the silent failure this project exists
    to argue against, and it was live in this file until a flaky artifact download
    surfaced it.
    """

    COMPUTED = "computed"
    INSUFFICIENT_DATA = "insufficient_data"
    UNAVAILABLE = "unavailable"


@dataclass
class DriftReport:
    status: DriftStatus = DriftStatus.UNAVAILABLE
    detail: str = ""
    features: list[dict] = field(default_factory=list)
    worst_feature: str | None = None
    worst_psi: float | None = None
    worst_threshold: float | None = None
    detected: bool = False

    @property
    def known(self) -> bool:
        """Whether this report is evidence about drift at all."""
        return self.status is DriftStatus.COMPUTED

    @property
    def summary(self) -> str:
        if not self.known:
            return f"drift UNKNOWN ({self.detail})"
        # Always report the threshold next to the score. A bare PSI is uninterpretable:
        # 0.26 is alarming for trip_distance and pure noise for DOLocationID.
        return (
            f"worst: {self.worst_feature} PSI={self.worst_psi:.4f} "
            f"vs calibrated threshold {self.worst_threshold:.4f}"
        )


@dataclass
class MonitorReport:
    window_start: str
    window_end: str
    total_predictions: int
    drift: DriftReport
    performance: PerformanceReport
    retrain_recommended: bool
    verdict: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def reference_features() -> pd.DataFrame | None:
    """The distribution the champion actually shipped with.

    Fetched from the champion's own MLflow run, not recomputed from data/raw. Those look
    equivalent and are not: data/raw moves on, and a reference recomputed from it would
    measure drift against a distribution this model never saw -- quietly answering a
    different question. It also means this job needs no access to the training data,
    which is why it can run anywhere.
    """
    try:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS)
    except Exception:
        log.exception("could not resolve the champion")
        return None

    # The download is retried because it is observably flaky: it fails intermittently
    # against the artifact proxy and succeeds on an immediate retry. A transient network
    # blip must not cost us the drift signal for a whole window.
    for attempt in range(1, ARTIFACT_DOWNLOAD_ATTEMPTS + 1):
        try:
            local = mlflow.artifacts.download_artifacts(
                run_id=mv.run_id, artifact_path=config.REFERENCE_ARTIFACT_DIR
            )
            parquet = next(Path(local).glob("*.parquet"), None)
            if parquet is None:
                log.warning(
                    "champion run %s has no reference sample; it predates reference logging",
                    mv.run_id,
                )
                return None
            return pd.read_parquet(parquet)
        except Exception:
            if attempt == ARTIFACT_DOWNLOAD_ATTEMPTS:
                log.exception(
                    "could not fetch the champion's reference sample after %d attempts", attempt
                )
                return None
            log.warning("reference download failed (attempt %d); retrying", attempt)
            time.sleep(attempt)
    return None


def current_features(window: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the model matrix from logged requests.

    Derived exactly as at serving time: the log stores raw inputs, not features, so the
    comparison is against what the model actually saw.
    """
    if window.empty:
        return pd.DataFrame(columns=config.FEATURES)
    raw = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(window["pickup_datetime"]),
            **{feat: window[col] for col, feat in LOG_TO_FEATURE.items()},
        }
    )
    return features.build_features(raw)


def baseline_mae() -> float | None:
    """The MAE the champion achieved on its own holdout, when it was promoted.

    This is the honest reference for "has it got worse?". Note this is a *different*
    question from the promotion gate's, which compares two models on the same current
    data and must never use a stored metric (see registry.py). Here we are asking
    whether one model has degraded against its own shipping-day performance, so its
    stored metric is exactly the right number.
    """
    try:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS)
        return client.get_run(mv.run_id).data.metrics.get("mae")
    except Exception:
        log.exception("could not read the champion's baseline MAE")
        return None


def assess_performance(window: pd.DataFrame, p: params.Params) -> PerformanceReport:
    labelled = window.dropna(subset=["actual_duration_min"]) if not window.empty else window
    n = len(labelled)
    base = baseline_mae()

    if n < p.monitoring.min_labelled_predictions:
        return PerformanceReport(
            labelled_predictions=n,
            live_mae=None,
            baseline_mae=base,
            degradation_pct=None,
            degraded=False,
            reason=(
                f"only {n} labelled predictions; need "
                f"{p.monitoring.min_labelled_predictions} before judging performance"
            ),
        )

    live = float(
        (labelled["predicted_duration_min"] - labelled["actual_duration_min"]).abs().mean()
    )
    if base is None:
        return PerformanceReport(n, live, None, None, False, "no baseline MAE on the champion run")

    degradation = 100.0 * (live / base - 1.0)
    degraded = degradation > p.monitoring.mae_degradation_pct
    return PerformanceReport(
        labelled_predictions=n,
        live_mae=live,
        baseline_mae=base,
        degradation_pct=degradation,
        degraded=degraded,
        reason=(
            f"live MAE {live:.3f} vs shipping-day {base:.3f} = {degradation:+.1f}% "
            f"({'over' if degraded else 'within'} the "
            f"{p.monitoring.mae_degradation_pct}% tolerance)"
        ),
    )


def assess_drift(window: pd.DataFrame, p: params.Params) -> DriftReport:
    if len(window) < p.monitoring.min_predictions_for_drift:
        return DriftReport(
            status=DriftStatus.INSUFFICIENT_DATA,
            detail=(
                f"{len(window)} predictions in window; need "
                f"{p.monitoring.min_predictions_for_drift}"
            ),
        )

    reference = reference_features()
    if reference is None:
        return DriftReport(
            status=DriftStatus.UNAVAILABLE,
            detail="could not fetch the champion's reference sample",
        )

    results = drift.compare(
        reference,
        current_features(window),
        categorical=CATEGORICAL_FEATURES,
        convention=p.monitoring.psi_alert,
    )
    if not results:
        return DriftReport(
            status=DriftStatus.UNAVAILABLE,
            detail="reference and live traffic share no comparable features",
        )

    worst = results[0]
    return DriftReport(
        status=DriftStatus.COMPUTED,
        detail=f"{len(results)} features compared against {len(reference)} reference rows",
        features=[asdict(r) | {"severity": r.severity, "drifted": r.drifted} for r in results],
        worst_feature=worst.feature,
        worst_psi=worst.psi,
        worst_threshold=worst.threshold,
        detected=any(r.drifted for r in results),
    )


def decide(drift_report: DriftReport, perf: PerformanceReport) -> tuple[bool, str]:
    """Combine the two signals.

    Performance is the trigger; drift is never one. See the module docstring.

    The ordering matters. Degraded performance is decisive and needs no corroboration
    from drift -- the model is measurably worse, and why is a question for afterwards.
    Everything below that is about being honest as to how much we actually know.
    """
    if perf.degraded:
        return True, f"RETRAIN: performance degraded -- {perf.reason}"

    # Both signals blind. Never report this as OK: knowing nothing is not good news.
    if not drift_report.known and perf.live_mae is None:
        return False, (
            f"UNKNOWN: drift could not be computed ({drift_report.detail}) and {perf.reason}. "
            "This is not a clean bill of health -- the monitor is not currently able to tell "
            "whether anything is wrong, which is itself worth fixing."
        )

    if not drift_report.known:
        return False, (
            f"PARTIAL: performance holds -- {perf.reason} -- but drift could not be computed "
            f"({drift_report.detail}). Performance is the signal that matters, so this is not "
            "alarming; the early-warning half is simply down."
        )

    if drift_report.detected and perf.live_mae is None:
        return True, (
            f"RETRAIN: input drift detected ({drift_report.summary}) and there is not enough "
            "ground truth to tell whether it hurt. Drift alone is weak evidence, but drift "
            "with no way to check is worse than either."
        )

    if drift_report.detected:
        return False, (
            f"WATCH: input drift detected ({drift_report.summary}) but performance holds -- "
            f"{perf.reason}. The distribution moved without harming predictions, which is "
            "exactly the false alarm a drift-only monitor would have retrained on."
        )

    if perf.live_mae is None:
        return False, f"OK: no input drift. {perf.reason}"

    return False, (
        f"OK: no input drift, and performance holds -- {perf.reason}. Note that this is "
        "reassuring only because performance is being measured; PSI alone would say the same "
        "thing while the model rotted."
    )


def run(window_hours: int | None = None) -> MonitorReport:
    p = params.load()
    tracking.setup()
    mlflow.set_tracking_uri(tracking.tracking_uri())

    hours = window_hours or p.monitoring.window_hours
    since = datetime.now(UTC) - timedelta(hours=hours)

    engine = store.make_engine()
    if engine is None:
        raise RuntimeError("PREDICTIONS_DATABASE_URL is not set; nothing to monitor")

    window = store.fetch_window(engine, since=since)
    log.info("window: %d predictions since %s", len(window), since.isoformat())

    perf = assess_performance(window, p)
    drift_report = assess_drift(window, p)
    retrain, verdict = decide(drift_report, perf)

    log.info("drift: %s", drift_report.summary)
    log.info("performance: %s", perf.reason)
    log.info(verdict)

    return MonitorReport(
        window_start=since.isoformat(),
        window_end=datetime.now(UTC).isoformat(),
        total_predictions=len(window),
        drift=drift_report,
        performance=perf,
        retrain_recommended=retrain,
        verdict=verdict,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Check drift and performance; recommend a retrain")
    parser.add_argument("--window-hours", type=int, default=None)
    parser.add_argument(
        "--fail-on-retrain",
        action="store_true",
        help="exit 1 when a retrain is recommended, so CI can gate on it",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    report = run(args.window_hours)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (config.METRICS_DIR / "monitor.json").write_text(report.to_json())
    log.info("wrote metrics/monitor.json")

    return 1 if (args.fail_on_retrain and report.retrain_recommended) else 0


if __name__ == "__main__":
    raise SystemExit(main())
