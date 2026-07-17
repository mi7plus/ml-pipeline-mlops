"""Train the trip-duration model, track the run, and decide whether it ships.

The model is intentionally plain. This project is about the pipeline around it, so the
bar is "honestly evaluated and clearly better than guessing the mean", not "squeezed for
every last point of accuracy".

Training and promotion are separate steps on purpose -- see registry.py.
"""

from __future__ import annotations

import argparse
import json
import logging

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from taxi_pipeline import config, data, features, params, registry, tracking

log = logging.getLogger(__name__)


def time_split(df: pd.DataFrame, holdout_frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically, not randomly.

    Production only ever predicts forward, so the holdout must sit strictly after the
    training data. notebooks/01_eda.ipynb section 6 measures the cost of this at ~0.003
    R2 over a single month -- negligible, and adopted anyway because the honest default
    is cheaper to keep than to retrofit.
    """
    df = df.sort_values("tpep_pickup_datetime")
    cut = int(len(df) * (1 - holdout_frac))
    return df.iloc[:cut], df.iloc[cut:]


def naive_baseline(y_train: pd.Series, y_test: pd.Series) -> dict[str, float]:
    """Predict-the-mean, so the model's numbers have something to beat."""
    guess = np.full(len(y_test), y_train.mean())
    return {
        "baseline_rmse": float(root_mean_squared_error(y_test, guess)),
        "baseline_mae": float(mean_absolute_error(y_test, guess)),
    }


def train(p: params.Params | None = None, *, register: bool = True) -> dict:
    p = p or params.load()
    tracking.setup()

    df = data.load_months(p.train_months)
    if p.sample and p.sample < len(df):
        df = df.sample(p.sample, random_state=p.random_state)
        log.info("subsampled to %d rows", len(df))

    train_df, test_df = time_split(df, p.holdout_frac)
    X_train, y_train = features.split_xy(train_df)
    X_test, y_test = features.split_xy(test_df)
    log.info("train=%d rows, holdout=%d rows", len(X_train), len(X_test))

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                **p.model_kwargs,
                "train_months": ",".join(p.train_months),
                "sample": p.sample,
                "holdout_frac": p.holdout_frac,
                "n_train_rows": len(X_train),
                "n_holdout_rows": len(X_test),
            }
        )
        # Which data and which code produced this. Without these, the run records a
        # score but not a way back to it.
        mlflow.set_tags(tracking.provenance())

        model = XGBRegressor(**p.model_kwargs)
        model.fit(X_train, y_train)

        metrics = registry.evaluate(model, X_test, y_test)
        metrics.update(naive_baseline(y_train, y_test))
        mlflow.log_metrics(metrics)

        log.info(
            "mean-guess baseline: rmse=%.3f mae=%.3f",
            metrics["baseline_rmse"],
            metrics["baseline_mae"],
        )
        log.info(
            "model: rmse=%.3f mae=%.3f r2=%.3f", metrics["rmse"], metrics["mae"], metrics["r2"]
        )

        # The champion is re-scored on *this* holdout rather than trusted from its own
        # stored metrics. See registry.py for why that distinction is load-bearing.
        champion_metrics = registry.score_champion_on(X_test, y_test) if register else None
        if champion_metrics:
            log.info(
                "champion re-scored on this holdout: rmse=%.3f mae=%.3f r2=%.3f",
                champion_metrics["rmse"],
                champion_metrics["mae"],
                champion_metrics["r2"],
            )
            mlflow.log_metrics({f"champion_{k}": v for k, v in champion_metrics.items()})

        decision = registry.decide(metrics, champion_metrics, p.promotion)
        mlflow.set_tags(
            {"promotion.promoted": str(decision.promote), "promotion.reason": decision.reason}
        )
        log.info(
            "promotion: %s -- %s", "PROMOTE" if decision.promote else "REJECT", decision.reason
        )

        result = {
            "run_id": run.info.run_id,
            "metrics": metrics,
            "champion_metrics": champion_metrics,
            "promoted": decision.promote,
            "reason": decision.reason,
        }

        if not register:
            return result

        _log_reference_sample(X_train, p)

        info = mlflow.xgboost.log_model(
            model,
            name="model",
            signature=infer_signature(X_test, model.predict(X_test)),
            input_example=X_test.head(3),
            registered_model_name=config.REGISTERED_MODEL,
        )
        version = _version_of(info)
        result["model_version"] = version

        if decision.promote:
            registry.promote(MlflowClient(), version)
        result["champion_version"] = registry.champion_version(MlflowClient())
        return result


def _log_reference_sample(X_train: pd.DataFrame, p: params.Params) -> None:
    """Ship a sample of the training distribution alongside the model.

    The drift monitor needs something to compare live traffic against. Recomputing that
    from data/raw at monitoring time looks equivalent and is not: data/raw moves on, and
    the monitor would then measure drift against a distribution the model was never
    trained on -- silently answering a different question than the one asked.

    Attaching the reference to the run makes it immutable and travels with the model, so
    the monitor asks "how far has traffic moved from what *this model* saw?" -- the only
    version of the question that means anything. It also means the monitoring job needs
    no access to the training data at all, which is what lets it run in a container that
    has no business holding 500MB of parquet.
    """
    n = min(len(X_train), config.REFERENCE_SAMPLE_ROWS)
    sample = X_train.sample(n, random_state=p.random_state) if n < len(X_train) else X_train
    path = config.PROJECT_ROOT / "reference_sample.parquet"
    try:
        sample.to_parquet(path, index=False)
        mlflow.log_artifact(str(path), artifact_path=config.REFERENCE_ARTIFACT_DIR)
        log.info("logged reference sample of %d rows for drift monitoring", len(sample))
    finally:
        path.unlink(missing_ok=True)


def _version_of(info) -> str:
    """Dig the registered version out of the log_model result."""
    registered = getattr(info, "registered_model_version", None)
    if registered is not None:
        return str(registered)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{config.REGISTERED_MODEL}'")
    return str(max(int(v.version) for v in versions))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, track, and gate the duration model")
    parser.add_argument(
        "--sample", type=int, default=None, help="override params.yaml train.sample"
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="track the run but skip the registry and the promotion gate",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    p = params.load()
    if args.sample is not None:
        p = params.Params(**{**p.__dict__, "sample": args.sample})

    result = train(p, register=not args.no_register)

    # DVC reads this file as the stage's metrics output.
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (config.METRICS_DIR / "train.json").write_text(json.dumps(result, indent=2, default=str))
    log.info("wrote metrics/train.json")


if __name__ == "__main__":
    main()
