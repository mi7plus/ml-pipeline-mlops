"""Tests for the two-signal decision logic.

`monitor.decide` is pure, so the retraining decision is testable without a database, a
tracking server, or a model. These tests encode the project's central argument: input
drift never triggers a retrain on its own, and "we could not measure" is never reported
as "everything is fine".
"""

from __future__ import annotations

import pandas as pd
import pytest

from taxi_pipeline import monitor
from taxi_pipeline.monitor import DriftReport, DriftStatus, PerformanceReport


def perf(
    *,
    degraded: bool = False,
    live_mae: float | None = 2.6,
    labelled: int = 500,
    reason: str = "reason",
) -> PerformanceReport:
    return PerformanceReport(
        labelled_predictions=labelled,
        live_mae=live_mae,
        baseline_mae=2.5,
        degradation_pct=30.0 if degraded else 4.0,
        degraded=degraded,
        reason=reason,
    )


def drift_report(
    *, status: DriftStatus = DriftStatus.COMPUTED, detected: bool = False
) -> DriftReport:
    return DriftReport(
        status=status,
        detail="detail",
        features=[{"feature": "zone"}] if status is DriftStatus.COMPUTED else [],
        worst_feature="zone",
        worst_psi=0.4 if detected else 0.05,
        worst_threshold=0.25,
        detected=detected,
    )


def test_degraded_performance_triggers_a_retrain():
    retrain, verdict = monitor.decide(drift_report(), perf(degraded=True))
    assert retrain
    assert verdict.startswith("RETRAIN")


def test_performance_triggers_even_when_drift_is_silent():
    """The project's central claim, as an executable assertion.

    This is the 2024-02 case: every feature's PSI below threshold while the model is 30%
    worse. A drift-only monitor reports all-clear here.
    """
    retrain, verdict = monitor.decide(
        drift_report(detected=False), perf(degraded=True, reason="live MAE 3.28 vs 2.52 = +30.2%")
    )
    assert retrain, "performance must trigger regardless of what drift says"


def test_drift_alone_does_not_trigger_a_retrain():
    """Drift is an early warning, never a trigger. Retraining on it is retraining on noise."""
    retrain, verdict = monitor.decide(drift_report(detected=True), perf(degraded=False))
    assert not retrain
    assert verdict.startswith("WATCH")


def test_drift_without_any_ground_truth_does_trigger():
    """Drift plus no way to check is worse than either alone."""
    retrain, verdict = monitor.decide(drift_report(detected=True), perf(live_mae=None, labelled=3))
    assert retrain


def test_unavailable_drift_is_never_reported_as_no_drift():
    """The bug a flaky artifact download exposed.

    A failed drift computation used to be indistinguishable from a clean one, so a
    broken monitor said "OK: no input drift" -- reassurance it had not earned.
    """
    _, verdict = monitor.decide(drift_report(status=DriftStatus.UNAVAILABLE), perf())
    assert "no input drift" not in verdict
    assert verdict.startswith("PARTIAL")


def test_knowing_nothing_at_all_is_not_reported_as_ok():
    _, verdict = monitor.decide(
        drift_report(status=DriftStatus.UNAVAILABLE), perf(live_mae=None, labelled=0)
    )
    assert verdict.startswith("UNKNOWN")
    assert not verdict.startswith("OK")


def test_insufficient_data_is_not_a_clean_bill_of_health():
    _, verdict = monitor.decide(drift_report(status=DriftStatus.INSUFFICIENT_DATA), perf())
    assert not verdict.startswith("OK")


def test_healthy_verdict_names_the_reason_it_is_trustworthy():
    """An all-clear should say *why* it is credible, not merely assert itself."""
    _, verdict = monitor.decide(drift_report(detected=False), perf(degraded=False))
    assert verdict.startswith("OK")
    assert "performance" in verdict


@pytest.mark.parametrize("status", list(DriftStatus))
def test_every_verdict_is_non_empty(status):
    for degraded in (True, False):
        _, verdict = monitor.decide(drift_report(status=status), perf(degraded=degraded))
        assert verdict.strip()


def test_thin_evidence_does_not_condemn_a_model():
    """A handful of predictions can look catastrophic by chance."""
    p = _params_with(min_labelled=100)
    window = pd.DataFrame(
        {
            "predicted_duration_min": [10.0] * 5,
            "actual_duration_min": [90.0] * 5,  # wildly wrong, but only 5 rows
        }
    )
    report = monitor.assess_performance(window, p)
    assert not report.degraded
    assert "need 100" in report.reason


def test_unlabelled_predictions_do_not_count_towards_performance():
    p = _params_with(min_labelled=10)
    window = pd.DataFrame(
        {
            "predicted_duration_min": [10.0] * 20,
            "actual_duration_min": [12.0] * 5 + [None] * 15,
        }
    )
    report = monitor.assess_performance(window, p)
    assert report.labelled_predictions == 5
    assert report.live_mae is None, "5 labelled rows is below the threshold of 10"


def _params_with(*, min_labelled: int):
    from taxi_pipeline import params

    base = params.load()
    monitoring = params.MonitoringRules(
        window_hours=base.monitoring.window_hours,
        psi_warn=base.monitoring.psi_warn,
        psi_alert=base.monitoring.psi_alert,
        mae_degradation_pct=base.monitoring.mae_degradation_pct,
        min_labelled_predictions=min_labelled,
        min_predictions_for_drift=base.monitoring.min_predictions_for_drift,
    )
    return params.Params(**{**base.__dict__, "monitoring": monitoring})
