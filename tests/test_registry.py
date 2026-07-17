"""Tests for the promotion gate.

`registry.decide` is deliberately pure so the shipping decision can be tested without a
tracking server, a database, or a trained model.
"""

from __future__ import annotations

import pytest

from taxi_pipeline import registry
from taxi_pipeline.params import PromotionRules

RULES = PromotionRules(min_r2=0.70, max_mae_min=4.0, min_mae_improvement_min=0.05)


def metrics(mae: float = 2.5, r2: float = 0.85, rmse: float = 4.0) -> dict[str, float]:
    return {"mae": mae, "r2": r2, "rmse": rmse}


def test_first_model_is_promoted_when_it_clears_the_floor():
    d = registry.decide(metrics(), None, RULES)
    assert d.promote
    assert "no champion" in d.reason


def test_first_model_is_still_rejected_if_it_is_broken():
    """No champion is not a licence to ship anything."""
    assert not registry.decide(metrics(r2=0.1), None, RULES).promote


@pytest.mark.parametrize(
    ("candidate", "why"),
    [
        (metrics(r2=0.69), "R2 below floor"),
        (metrics(mae=4.1), "MAE above ceiling"),
    ],
)
def test_absolute_floor_rejects_regardless_of_champion(candidate, why):
    worse_champion = metrics(mae=99.0, r2=-5.0)
    assert not registry.decide(candidate, worse_champion, RULES).promote, why


def test_clear_improvement_promotes():
    d = registry.decide(metrics(mae=2.0), metrics(mae=2.5), RULES)
    assert d.promote
    assert "beats champion" in d.reason


def test_worse_challenger_is_rejected():
    assert not registry.decide(metrics(mae=3.0), metrics(mae=2.5), RULES).promote


def test_identical_model_does_not_displace_the_champion():
    """Retraining on unchanged data reproduces the champion; that is not an improvement.

    Without this rule a scheduled retrain would churn the champion pointer on noise.
    """
    d = registry.decide(metrics(mae=2.544), metrics(mae=2.544), RULES)
    assert not d.promote
    assert "+0.000" in d.reason


def test_improvement_smaller_than_the_margin_is_rejected():
    # 0.04 < 0.05 required
    assert not registry.decide(metrics(mae=2.46), metrics(mae=2.50), RULES).promote


def test_improvement_just_above_the_margin_is_promoted():
    # 0.06 clears the 0.05 requirement.
    #
    # The exact boundary is deliberately not tested. Floating point makes "an
    # improvement of exactly 0.05" undefined -- 2.50 - 2.45 evaluates to
    # 0.049999999999999822, which lands on the reject side. Pinning that down would be
    # asserting a contract arithmetic cannot honour, over an ambiguity worth 3 seconds
    # of predicted trip time.
    assert registry.decide(metrics(mae=2.44), metrics(mae=2.50), RULES).promote


def test_reason_is_populated_either_way():
    """The reason is logged to MLflow as the audit trail; it must never be empty."""
    for candidate, champion in [
        (metrics(mae=2.0), metrics(mae=2.5)),
        (metrics(mae=3.0), metrics(mae=2.5)),
        (metrics(r2=0.1), None),
        (metrics(), None),
    ]:
        assert registry.decide(candidate, champion, RULES).reason.strip()
