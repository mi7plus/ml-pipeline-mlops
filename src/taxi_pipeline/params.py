"""Loader for params.yaml.

Split of responsibility: params.yaml holds anything you would tune or experiment with
and is hashed by DVC; config.py holds static facts about the data. Keeping tunables in
one DVC-tracked file is what lets `dvc repro` know a run is stale.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import yaml

from taxi_pipeline import config

PARAMS_PATH = config.PROJECT_ROOT / "params.yaml"


@dataclass(frozen=True)
class PromotionRules:
    min_r2: float
    max_mae_min: float
    min_mae_improvement_min: float


@dataclass(frozen=True)
class MonitoringRules:
    window_hours: int
    psi_warn: float
    psi_alert: float
    mae_degradation_pct: float
    min_labelled_predictions: int
    min_predictions_for_drift: int


@dataclass(frozen=True)
class Params:
    train_months: list[str]
    drift_months: list[str]
    control_months: list[str]
    sample: int | None
    holdout_frac: float
    random_state: int
    model: dict[str, Any]
    promotion: PromotionRules
    monitoring: MonitoringRules

    @property
    def model_kwargs(self) -> dict[str, Any]:
        """XGBoost kwargs, including the settings that aren't tuning knobs."""
        return {
            **self.model,
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": -1,
        }


@lru_cache(maxsize=1)
def load(path: str | None = None) -> Params:
    raw = yaml.safe_load((PARAMS_PATH if path is None else path).read_text())
    return Params(
        train_months=raw["data"]["train_months"],
        drift_months=raw["data"]["drift_months"],
        control_months=raw["data"]["control_months"],
        sample=raw["train"]["sample"],
        holdout_frac=raw["train"]["holdout_frac"],
        random_state=raw["train"]["random_state"],
        model=raw["model"],
        promotion=PromotionRules(**raw["promotion"]),
        monitoring=MonitoringRules(**raw["monitoring"]),
    )
