"""MLflow wiring, and the provenance that makes a run reconstructible.

An MLflow run that records only hyperparameters and metrics cannot answer the question
that matters six months later: *which data produced this model?* These helpers pin each
run to the DVC content hash of the training data and the git commit of the code, so the
answer is recoverable from the run alone.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys

import mlflow
import yaml

from taxi_pipeline import config

log = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "http://localhost:5000"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def _allow_unicode_output() -> None:
    """Let MLflow's console output survive a non-UTF-8 terminal.

    MLflow prints a run-finished line containing an emoji. Windows consoles default to
    cp1252, which cannot encode it, so ending a run raises UnicodeEncodeError *after*
    the run has already succeeded -- a crash that reports nothing about the actual work.
    Reconfiguring here rather than demanding PYTHONUTF8=1 keeps the entry points working
    unchanged on a developer laptop and in CI.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # already-detached or captured streams
                pass


def setup() -> str:
    _allow_unicode_output()
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    return uri


def data_version() -> dict[str, str]:
    """The DVC content hash of data/raw.

    This is the load-bearing link. `data/raw.dvc` holds an md5 of the whole directory;
    git tracks that pointer, DVC's remote holds the bytes. Recording the hash here means
    a run can be traced to the exact data, and `dvc pull` can reconstruct it -- which is
    what "reproducible" has to mean beyond a hopeful README sentence.
    """
    dvc_file = config.DATA_DIR / "raw.dvc"
    if not dvc_file.exists():
        log.warning("data/raw.dvc missing; run is not reproducible from data version alone")
        return {}

    spec = yaml.safe_load(dvc_file.read_text())
    out = spec["outs"][0]
    return {
        "data.dvc_md5": out["md5"],
        "data.nfiles": str(out.get("nfiles", "")),
        "data.size_bytes": str(out.get("size", "")),
    }


def git_version() -> dict[str, str]:
    """The commit the code came from, and whether the tree was dirty.

    `dirty` matters more than it looks: a run made from uncommitted code cannot be
    reproduced from its commit hash, and recording that honestly is better than
    implying a provenance that does not exist.
    """

    def _git(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=config.PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {}

    status = _git("status", "--porcelain")
    return {
        "git.commit": commit,
        "git.branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "",
        "git.dirty": str(bool(status)),
    }


def trigger() -> dict[str, str]:
    """Why this run happened, when something bothered to say.

    A run that exists because a monitor found 30% degradation and a human approved a
    retrain is a different animal from one a developer started to try a hyperparameter,
    and six months later the metrics alone will not tell them apart. The CI retrain
    workflow requires a reason and passes it here.
    """
    reason = os.environ.get("RETRAIN_REASON", "").strip()
    return {"run.reason": reason} if reason else {}


def provenance() -> dict[str, str]:
    return {**data_version(), **git_version(), **trigger()}
