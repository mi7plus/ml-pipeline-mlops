# ml-pipeline-mlops

An end-to-end ML pipeline for NYC taxi trip-duration prediction: data versioning, experiment
tracking, a model registry, containerised serving, drift monitoring, and a retraining feedback loop.

The model is deliberately boring — a lightly-tuned XGBoost regressor. The pipeline around it is the
point.

## The finding that shaped this project

The project was specified to build an input-drift monitor: watch the live feature distribution,
compare it to training, alert when it moves. That is the standard design, and
[the EDA](notebooks/01_eda.ipynb) shows it would have failed silently.

A model trained on 2020-01 loses **22–39% MAE** on data from 2019-06, 2024-02 and 2025-02 — while
those periods show an input PSI of **~0.005**, fifty times *below* the threshold at which anyone would
look twice. The inputs are stable. The *relationship* moved: an identical trip (same zones, same hour,
same distance) took 13.1 minutes in 2020 and 15.3 minutes in 2024. The city got slower.

That is concept drift, and input-distribution monitoring is structurally blind to it. It catches the
regime change it is designed for — COVID scores PSI 0.64 and collapses R² from 0.849 to 0.348 — and
misses the slow rot entirely. The slow rot is the case that actually happens; a once-in-a-century shock
announces itself.

So this pipeline monitors **two signals with different jobs**:

| Signal | Ground truth? | Catches | Role |
|--------|---------------|---------|------|
| Input drift (PSI / Evidently) | not needed — fires instantly | regime change (COVID: PSI 0.64) | early warning |
| Live performance vs baseline MAE | required — must wait for labels | concept drift (the 22–39% rot) | **retraining trigger** |

An honest caveat: this domain is unusually lucky. Ground truth arrives in minutes, because the trip
ends and the true duration is known. A churn label takes months and a fraud chargeback takes weeks —
which is precisely *why* teams reach for input drift and inherit this blind spot. The lesson
generalises; the luck does not.

Two other assumptions the EDA tested and rejected, documented rather than buried:

- **NYC congestion pricing produces no measurable drift** (PSI ~0.002). It was this project's founding
  premise. Inside the tolled zone itself, mean speed moved 8.62 → 8.60 mph.
- **A chronological split costs nothing measurable here** (0.003 R² vs a random split). It is still the
  right default — production only extrapolates forward — but the textbook warning does not bite at a
  one-month horizon, and claiming otherwise would be a fiction.

## Architecture

```
TLC parquet  ──►  DVC (data versioning)  ──►  training  ──►  MLflow tracking
                        │                                          │
                   MinIO (S3 API)                          model registry
                                                                   │
                                                          FastAPI + Docker
                                                                   │
                                                     prediction + input log
                                                                   │
                                          ┌────────────────────────┴──────────────┐
                                   input drift (PSI)                performance vs baseline
                                     early warning                    retraining trigger
                                          └────────────────────────┬──────────────┘
                                                                   ▼
                                                        GitHub Actions retrain
```

Storage is **MinIO, not real S3** — but DVC reaches it over the S3 API through boto3, so the code path
is identical to AWS. Migrating to a real bucket means changing `endpointurl` in `.dvc/config` and
supplying different credentials. No pipeline code changes, and no cloud bill to build or demo this.

## Quickstart

Requires Docker and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # then edit the passwords
docker compose up -d --build  # MinIO :9100/:9101, MLflow :5000, API :8000, Postgres (internal)

uv venv --python 3.12
uv pip install -e ".[dev,data,notebook,api]"

# credentials go in the *local* config, which is gitignored
set -a && source .env && set +a
uv run dvc remote modify --local minio access_key_id     "$MINIO_ROOT_USER"
uv run dvc remote modify --local minio secret_access_key "$MINIO_ROOT_PASSWORD"

uv run dvc pull               # ~500MB of trip records from MinIO
uv run dvc repro              # train, track, and run the promotion gate
```

Then open MLflow at <http://localhost:5000>, the API docs at <http://localhost:8000/docs>, and
MinIO's console at <http://localhost:9101>.

Python is pinned to **3.12** rather than floating on the system interpreter, so the local environment
matches the `python:3.12-slim` base image used for serving.

### Ports

MinIO's host ports default to **9100/9101**, not the usual 9000/9001, because 9000 collides with
PhpStorm's Xdebug listener. Postgres publishes **no host port at all** — only MLflow talks to it, and
5432 is commonly already occupied. Override any of these in `.env`; if you move MinIO, update
`endpointurl` in `.dvc/config` to match.

## Pipeline

`dvc.yaml` defines the graph, so `dvc repro` retrains only when the data, code, or `params.yaml`
actually changed — 1.7s to skip versus ~34s to train.

The division of labour is deliberate:

| Owns | Component |
|------|-----------|
| Data, and the pipeline definition | DVC → MinIO |
| Runs, metrics, models, the registry | MLflow → Postgres + MinIO |

They are joined by provenance: every MLflow run is tagged with the `data.dvc_md5` of the training
data, the git commit, and whether the tree was dirty. That last tag is the honest one — a run made from
uncommitted code cannot be reproduced from its commit hash, and recording that beats implying a
provenance that doesn't exist.

The model is deliberately **not** a DVC output. Storing it in both DVC and the MLflow registry would
create two sources of truth about which model is live, and they would drift apart.

## The promotion gate

Training a model and deciding it is good enough to ship are separate decisions. `registry.py` owns the
second one, and every model is registered while only some are promoted — the registry keeps the
history, the `@champion` alias controls what serves.

**A challenger is compared to the champion re-scored on the challenger's own holdout, never to the
champion's stored metrics.** This falls directly out of the concept-drift finding above: stored metrics
were measured on whatever data was current at the time, so a 2020 model reports MAE 2.44 from its own
era while actually scoring 3.18 on 2024 data. Comparing a 2024 challenger's 2.9 against that stale 2.44
would reject a model that is genuinely better. Same data, same yardstick, or the comparison is fiction.

A challenger must also clear an absolute floor (R² ≥ 0.70), so "no champion exists" is not a licence to
ship anything, and beat the champion by a margin (0.05 min), so noise alone cannot churn the pointer.
Observed in practice: a model trained on 400k rows beat the 200k champion by 0.030 min — real, but 1.8
seconds, and correctly refused.

## Serving

`docker compose up -d` brings up a FastAPI service on :8000 that serves whatever is registered as
`taxi-duration-xgb@champion`. Browsable docs at <http://localhost:8000/docs>.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "pickup_datetime": "2020-01-15T09:30:00",
  "PULocationID": 140, "DOLocationID": 236,
  "trip_distance": 2.4, "passenger_count": 1
}'
# {"predicted_duration_min":16.71,"model_version":"1","logged":true}
```

| Endpoint | Purpose |
|----------|---------|
| `POST /predict` | Quote a trip duration |
| `GET /health` | Liveness and readiness; reports `degraded` when no model is loaded |
| `GET /model` | Which version is serving, and on what features |
| `POST /reload` | Re-read the champion, so a promotion takes effect without a restart |

Three decisions worth naming:

**Features are derived server-side by the same code that trained the model.** The request carries a
`pickup_datetime`, never a `pickup_hour`. If clients computed features, training and serving would skew
the first time either side changed its mind about what an "hour" means — producing a model that scores
well offline and is quietly wrong in production. `api.py` imports `features.build_features`; it does not
reimplement it.

**The service boots degraded rather than refusing to start.** If MLflow is unreachable or nothing is
promoted, the container comes up and `/health` says so, and `/predict` returns 503 with the reason. A
container that exits on startup gives an orchestrator nothing to probe and no way to show *why*. The
health check reports OK only when a model is genuinely loaded — one that says OK while unable to serve
turns a visible outage into a silent one.

**Validation mirrors the training distribution.** A 500-mile trip is refused with `trip_distance 500.0
is outside the range the model was trained on (0.1-100.0 miles)` rather than answered confidently. The
model has no basis for that request.

Sanity check that the model learned more than distance: the same 2.4-mile trip is quoted at **16.71 min
at 09:30** and **8.81 min at 03:00**.

### The prediction log

Every prediction is written to a `prediction_log` table in its own Postgres database — deliberately not
MLflow's, so an MLflow schema migration can never touch application data. Logging is best-effort: a
failed write is logged loudly but never fails a prediction the model already computed, and the response's
`logged` field reports what actually happened.

The table carries a nullable `actual_duration_min`, backfilled when the trip completes. That column is
the Phase 5 substrate: the inputs enable drift detection, and the labels enable the performance
monitoring that the EDA showed is the signal that actually matters.

## Data

Public [NYC TLC yellow taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
Months are chosen from evidence, not convenience — see [the EDA](notebooks/01_eda.ipynb) §8:

| Months | Role |
|--------|------|
| 2020-01, 2020-02 | training (pre-COVID) |
| 2020-03, 2020-04 | drift replay — 2020-03 drifts *mid-month*, so the monitor can be watched crossing its threshold |
| 2019-06, 2024-02, 2025-02 | controls: input-stable but performance-degrading, i.e. the cases PSI misses |

### Why every fare column is excluded

The NYC meter charges by time and distance *jointly* — it accrues per unit time below ~12 mph. So
`fare_amount` is not merely correlated with trip duration; it is partly computed from it. Admitting the
fare columns lifts R² from 0.814 to 0.914, and the entire gain is fiction: at quote time the fare does
not exist, because the trip has not happened. `tests/test_features.py` enforces this as an executable
rule, so a future retrain cannot quietly undo it.

## Notebooks

Paired `.py` / `.ipynb` via [jupytext](https://jupytext.readthedocs.io/). The `.py` is the reviewable
source — it diffs as code instead of as a wall of JSON — and the `.ipynb` carries the executed outputs.

```bash
uv run jupytext --to notebook --execute notebooks/01_eda.py
```

## Secrets

`.dvc/config` is committed and holds the bucket URL and endpoint. `.dvc/config.local` and `.env` hold
credentials and are gitignored. `dvc remote modify` **without `--local`** silently writes keys into the
committed file, so `tests/test_repo_hygiene.py` fails the build if that happens — a leaked key in a
public repo cannot be unpublished.

## Status

- [x] **Phase 1** — dataset, cleaning, baseline model (R² 0.848, MAE 2.52 min, against a 7.18 mean-guess baseline)
- [x] **Phase 1.5** — EDA justifying every feature and modelling decision
- [x] **Phase 2** — DVC data versioning against MinIO over the S3 API
- [x] **Phase 3** — `dvc.yaml` pipeline, MLflow tracking, registry, and the promotion gate
- [x] **Phase 4** — FastAPI serving, containerised, with a prediction log
- [ ] **Phase 5** — drift + performance monitoring, and the retraining trigger
- [ ] **Phase 6** — CI, and a retrain workflow the monitor can fire
