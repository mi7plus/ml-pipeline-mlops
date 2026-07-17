"""The promotion gate: deciding whether a trained model is allowed to ship.

Training a model and declaring it good enough to serve are two different decisions, and
conflating them is how bad models reach production. This module owns the second one.

The central rule: **a challenger is compared to the champion re-scored on the
challenger's own holdout, never to the champion's stored metrics.** Stored metrics were
measured on whatever data was current at the time, and notebooks/01_eda.ipynb section 8
shows exactly why that makes them useless for comparison -- a 2020-01 model reports MAE
2.44 from its own era while actually scoring 3.18 on 2024 data. Comparing a 2024
challenger's 2.9 against that stale 2.44 would reject a model that is in fact better.
Same data, same yardstick, or the comparison is fiction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from taxi_pipeline import config
from taxi_pipeline.params import PromotionRules

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    pred = model.predict(X)
    return {
        "rmse": float(root_mean_squared_error(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


def decide(
    candidate: dict[str, float],
    champion: dict[str, float] | None,
    rules: PromotionRules,
) -> Decision:
    """Pure decision logic, so the gate is testable without a registry.

    `champion` must have been scored on the *same* data as `candidate`.
    """
    if candidate["r2"] < rules.min_r2:
        return Decision(False, f"R2 {candidate['r2']:.4f} below floor {rules.min_r2}")
    if candidate["mae"] > rules.max_mae_min:
        return Decision(False, f"MAE {candidate['mae']:.3f} above ceiling {rules.max_mae_min}")

    if champion is None:
        return Decision(True, "no champion exists; promoting first model that clears the floor")

    improvement = champion["mae"] - candidate["mae"]
    if improvement < rules.min_mae_improvement_min:
        return Decision(
            False,
            f"MAE {candidate['mae']:.3f} vs champion {champion['mae']:.3f} on the same holdout: "
            f"improvement {improvement:+.3f} min < required {rules.min_mae_improvement_min} min",
        )

    return Decision(
        True,
        f"MAE {candidate['mae']:.3f} beats champion {champion['mae']:.3f} on the same holdout "
        f"by {improvement:.3f} min",
    )


def champion_version(client: MlflowClient) -> str | None:
    try:
        mv = client.get_model_version_by_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS)
        return mv.version
    except MlflowException:
        return None


def load_champion():
    """Load the current champion, or None if nothing has been promoted yet."""
    uri = f"models:/{config.REGISTERED_MODEL}@{config.CHAMPION_ALIAS}"
    try:
        return mlflow.xgboost.load_model(uri)
    except MlflowException:
        return None


def score_champion_on(X: pd.DataFrame, y: pd.Series) -> dict[str, float] | None:
    """Re-score the champion on the challenger's holdout. See the module docstring."""
    model = load_champion()
    if model is None:
        return None
    return evaluate(model, X, y)


def promote(client: MlflowClient, version: str) -> None:
    client.set_registered_model_alias(config.REGISTERED_MODEL, config.CHAMPION_ALIAS, version)
    log.info("promoted version %s to @%s", version, config.CHAMPION_ALIAS)
