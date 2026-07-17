# ml-pipeline-mlops

Trip-duration prediction for NYC yellow taxis, wrapped in the infrastructure a model needs to survive
contact with production: versioned data, tracked experiments, a model registry with a promotion gate,
a containerised API, monitoring, and a retraining loop.

The model itself is a lightly-tuned XGBoost regressor. It isn't the interesting part and I didn't spend
much time on it: MAE 2.52 minutes, R² 0.848, against 7.18 for guessing the mean. Good enough to be worth
serving, which is all it needs to be.

## What I found along the way

I set out to build the usual drift monitor: compare the live feature distribution against training,
alert when it moves. Then I ran [the EDA](notebooks/01_eda.ipynb) and found that monitor would have
been useless here.

Take a model trained on January 2020 and score it on 2019-06, 2024-02 or 2025-02. It loses 22-39% of
its MAE. Now compute PSI on the inputs for those same periods: about 0.005, which is fifty times below
the level anyone would bother looking at. The inputs barely moved. What moved was the relationship
between them and the answer. The same trip (same zones, same hour, same distance) took 13.1 minutes in
2020 and 15.3 in 2024, because the city got slower.

That's concept drift, and input monitoring can't see it. It does catch the thing it's built for: COVID
scores PSI 0.64 and drops R² from 0.849 to 0.348. But a once-in-a-century shock announces itself
anyway. The slow rot is what you actually have to worry about, and PSI sleeps through it.

So there are two signals here, with different jobs:

| Signal | Needs labels? | Catches | Job |
|--------|---------------|---------|-----|
| Input drift (PSI) | no, fires immediately | regime change (COVID: PSI 0.64) | early warning |
| Live MAE vs shipping-day MAE | yes, waits for ground truth | concept drift (the 22-39% rot) | retraining trigger |

One caveat I want to be upfront about: this problem is unusually lucky. The trip ends a few minutes
later, so ground truth shows up almost immediately. A churn label takes months. That lag is exactly why
teams reach for input drift in the first place, and why they inherit its blind spot. The lesson
transfers; the luck doesn't.

Two other things the EDA killed:

- **Congestion pricing does nothing measurable.** This project was originally going to demo drift using
  NYC's January 2025 congestion charge. PSI came out at ~0.002. Inside the tolled zone, mean speed went
  from 8.62 to 8.60 mph. There's no signal there.
- **The chronological split buys nothing here.** It scores 0.003 R² below a random split, which is
  noise. I kept it because production only ever predicts forward, but the usual warning about random
  splits doesn't bite over a single month and I'm not going to pretend it does.

## Architecture

![End-to-end ML pipeline: raw data flows through DVC-versioned storage into an MLflow-tracked training
pipeline, producing a model that is registered, served behind a containerised API, and monitored for
both input drift and live performance, where measured degradation proposes a retrain that a human
approves.](docs/ml_pipeline_mlops_architecture.svg)

Two things about the loop that the picture flattens:

Degradation proposes the retrain. Drift doesn't trigger anything on its own, for the reason above.

"Proposes" is literal: the monitor opens an issue and a person decides. More on why in
[CI](#ci-and-the-retrain-loop).

Storage is MinIO rather than real S3, but DVC talks to it over the S3 API through boto3, so it's the
same code path AWS would take. Moving to a real bucket is an `endpointurl` change in `.dvc/config` plus
credentials. That's the whole reason I didn't just point DVC at a local directory.

## Quickstart

Needs Docker and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # change the passwords
docker compose up -d --build  # MinIO :9100/:9101, MLflow :5000, API :8000, Postgres :5433

uv venv --python 3.12
uv pip install -e ".[dev,data,notebook,api]"

# credentials go in the local config, which is gitignored
set -a && source .env && set +a
uv run dvc remote modify --local minio access_key_id     "$MINIO_ROOT_USER"
uv run dvc remote modify --local minio secret_access_key "$MINIO_ROOT_PASSWORD"

uv run dvc pull               # ~500MB of trip records
uv run dvc repro              # train, track, run the promotion gate
```

MLflow is at <http://localhost:5000>, the API docs at <http://localhost:8000/docs>, MinIO's console at
<http://localhost:9101>.

Python is pinned to 3.12 so the local environment matches the `python:3.12-slim` image the API runs on.

### Ports

The defaults avoid things that tend to be running already. MinIO is on 9100/9101 because PhpStorm holds
9000 for Xdebug, and Postgres is on 5433 because 5432 was taken. Postgres needs a published port because
the monitoring job runs from the repo (it reads `params.yaml`, which isn't in any image, and CI will run
it the same way from a checkout). Override any of them in `.env`. If you move MinIO, update
`endpointurl` in `.dvc/config` too.

## How it fits together

`dvc.yaml` holds the pipeline, so `dvc repro` only retrains when the data, the code, or `params.yaml`
actually changed. 1.7s to skip, ~34s to train.

DVC owns the data and the pipeline definition. MLflow owns runs, metrics, models and the registry. The
join between them is provenance: every run gets tagged with the `data.dvc_md5` of its training data, the
git commit, and whether the tree was dirty at the time. That last tag matters more than it sounds. A run
built from uncommitted code can't be reproduced from its commit hash, and I'd rather record that than
imply a provenance that doesn't exist.

The model isn't a DVC output. If it lived in both DVC and the MLflow registry there'd be two answers to
"what's in production", and eventually they'd disagree.

### The promotion gate

Training a model and deciding to ship it are separate decisions. `registry.py` owns the second one.
Every model gets registered; only some get promoted. The registry keeps the history and the `@champion`
alias decides what serves.

The rule that matters: a challenger is compared against the champion **re-scored on the challenger's own
holdout**, never against the champion's stored metrics. This falls straight out of the concept drift
finding. A 2020 model reports MAE 2.44 from its own era but actually scores 3.18 on 2024 data, so
comparing a 2024 challenger's 2.9 against that stale 2.44 would throw away a better model. Same data or
the comparison means nothing.

There's also an absolute floor (R² ≥ 0.70) so an empty registry isn't a licence to ship anything, and a
margin (0.05 min) so noise can't churn the champion pointer. That one earned itself early: a model
trained on 400k rows beat the 200k champion by 0.030 min. Real, but 1.8 seconds, and not worth a swap.

## Serving

`docker compose up -d` starts a FastAPI service on :8000 serving `taxi-duration-xgb@champion`. Docs at
<http://localhost:8000/docs>.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "pickup_datetime": "2020-01-15T09:30:00",
  "PULocationID": 140, "DOLocationID": 236,
  "trip_distance": 2.4, "passenger_count": 1
}'
# {"predicted_duration_min":16.71,"model_version":"1","logged":true,"prediction_id":7}
```

| Endpoint | Purpose |
|----------|---------|
| `POST /predict` | Quote a trip duration |
| `GET /health` | Liveness and readiness; reports `degraded` when no model is loaded |
| `GET /model` | Which version is serving, and on what features |
| `POST /reload` | Re-read the champion so a promotion takes effect without a restart |
| `POST /outcome` | Report a trip's real duration, which is what makes performance monitoring possible |

A few decisions worth explaining:

**Features are built server-side, by the same code that trained the model.** The request sends a
`pickup_datetime`, not a `pickup_hour`. If callers computed features themselves, training and serving
would drift apart the first time either side changed its mind about what an hour is, and you'd get a
model that looks fine offline and is wrong in production. `api.py` imports `features.build_features`
rather than reimplementing it.

**The service boots degraded instead of refusing to start.** If MLflow is down or nothing is promoted,
the container still comes up, `/health` says `degraded`, and `/predict` returns 503 with the reason. A
container that exits on startup gives you nothing to probe. `/health` only reports ok when a model is
really loaded, because a health check that lies turns an outage into a silent one.

**Validation matches the training distribution.** A 500-mile trip gets refused (`trip_distance 500.0 is
outside the range the model was trained on (0.1-100.0 miles)`) instead of answered. The model has no
basis for it.

Quick sanity check that it learned more than distance: the same 2.4-mile trip quotes 16.71 min at 09:30
and 8.81 min at 03:00.

### The prediction log

Predictions go to a `prediction_log` table in its own Postgres database, kept separate from MLflow's so
an MLflow migration can't touch application data. Writes are best-effort: a failed insert gets logged
loudly but never fails a prediction that already succeeded, and the `logged` field in the response tells
you which happened.

The table has a nullable `actual_duration_min` that gets filled in when the trip finishes. The inputs
feed drift detection; that column feeds performance monitoring, which per the EDA is the half that
actually matters.

## Monitoring, and how to see it work

Replay real months through the running API. Nothing is injected. These are the months that happened.

```bash
python -m taxi_pipeline.replay --month 2024-02 --limit 5000
python -m taxi_pipeline.monitor
```

Each replayed trip gets POSTed to `/predict` like any other request. Since it's history, we already know
how long it took, so the answer goes back to `/outcome` the way a dispatch system would report it.

| Replay | Max input PSI | Live performance | Verdict |
|--------|---------------|------------------|---------|
| 2020-01 (training month) | 0.12, quiet | +5.3% | `OK` |
| 2024-02 (silent concept drift) | 0.12, quiet | +30.2% | `RETRAIN` |
| 2020-04 (COVID) | 0.77, screaming | +84.4% | `RETRAIN` |

The middle row is the point of the whole project. Every feature sits below the 0.25 threshold, the worst
one at under half of it, while the model is 30% worse than the day it shipped. A drift-only monitor
reports all clear. Only performance catches it. The +30.2% measured through the live API lines up with
the 29.9% the notebook predicted, which was a nice check that the analysis and the running system agree.

### The textbook PSI thresholds don't survive contact with real data

Everyone quotes 0.10 / 0.25. Those numbers assume something like ten bins and a healthy sample. Here's
what you get sampling the reference against *itself*, where there is no drift by construction:

| feature | categories | median null PSI @ n=1200 | @ n=5000 | @ n=20000 |
|---------|-----------|--------------------------|----------|-----------|
| DOLocationID | 218 | 0.248 | 0.061 | 0.014 |
| PULocationID | 129 | 0.134 | 0.035 | 0.008 |
| pickup_hour | 24 | 0.020 | 0.005 | 0.001 |
| trip_distance | continuous | 0.007 | 0.002 | 0.000 |

At a 1200-row window DOLocationID's noise floor is 0.248, sitting right on the "take action" line. Half
of all healthy windows would fire. I know because mine did, on its first run, against the same month the
model trained on.

Skew turns out to drive this rather than cardinality. A long tail of rare categories has huge relative
sampling variance. Same 200 categories at n=1200: uniform floors at 0.19, Zipf-ish at 0.35.

So every feature gets `max(convention, measured noise floor at this window size)`. The floor stops false
alarms on small windows; the convention stops alerting on real-but-pointless shifts once the window is
big enough to resolve them, which is the same problem as reading a KS p-value at production sample
sizes. Scores are always printed next to their threshold, since a bare PSI tells you nothing: 0.26 is
alarming for `trip_distance` and noise for `DOLocationID`.

### "Unknown" is not "fine"

A flaky artifact download turned up a bug I'd written straight into the monitor. When the drift
computation failed, the result was indistinguishable from a clean one, so a broken monitor cheerfully
reported `OK: no input drift`. It hadn't found no drift. It hadn't looked. Drift results now carry an
explicit status and the verdict separates `OK` from `PARTIAL` from `UNKNOWN`.

### Why I didn't use Evidently

PSI is about twenty lines, and the two-signal split isn't something a drift library does for you. The
calibration above only exists because I could see inside the statistic and measure its noise floor. If
this needed a hosted dashboard instead of a number and a decision, Evidently would be the obvious call.

## CI and the retrain loop

[`ci.yml`](.github/workflows/ci.yml) runs ruff, the test suite, and a build of both images on every
push. The tests don't need Docker, a database, MLflow, or the 500MB of parquet: the API tests use a stub
model and the drift and gate logic is pure. It finishes in about 30 seconds, which is the only reason
anyone keeps running it. Building the images every time catches the Dockerfile that quietly broke three
commits ago.

[`monitor.yml`](.github/workflows/monitor.yml) runs on a schedule and files an issue with the drift
table and the performance numbers. It never kicks off a retrain.
[`retrain.yml`](.github/workflows/retrain.yml) is manual.

That gap is on purpose, and not out of general nervousness about automation. The promotion gate already
stops a bad *model* from shipping, so an automatic retrain is safer than it first looks; worst case you
burn some compute. What the gate can't catch is bad *data*. It scores the challenger on a holdout drawn
from the same incoming data that trained it, so if that data is broken (bad upstream feed, changed
units, botched backfill) the model learns the breakage and the holdout rewards it for learning it. Both
halves of the check come from the same poisoned well, and it sails through.

So the question left for a person isn't "is the model worse", which the monitor already answered. It's
*why*. If the world changed, retrain. If something upstream broke, fix the feed, because retraining on
it just teaches the model the bug. Nothing in the pipeline can tell those apart and they want opposite
responses.

The retrain workflow doesn't decide whether the model ships, either. That's `registry.py`, and it runs
the same way whether training started on a laptop, on a schedule, or in CI. If CI could promote by some
route the gate doesn't cover, there'd be two answers to what's in production.

### A limitation

`monitor.yml` and `retrain.yml` need a self-hosted runner, because the DVC remote is a local MinIO and
MLflow isn't public. That's the bill for the local-first storage decision, and it comes due here. Against
a real S3 remote both would run GitHub-hosted with credentials in secrets and nothing else about them
would change.

## Data

Public [NYC TLC yellow taxi trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
The months are picked from evidence rather than convenience; see [the EDA](notebooks/01_eda.ipynb) §8.

| Months | Role |
|--------|------|
| 2020-01, 2020-02 | training (pre-COVID) |
| 2020-03, 2020-04 | drift replay. 2020-03 drifts mid-month, so you can watch the monitor cross its threshold |
| 2019-06, 2024-02, 2025-02 | controls: input-stable but performance-degrading, i.e. what PSI misses |

### Why the fare columns are all excluded

The NYC meter charges on time and distance together; below about 12 mph it's accruing per minute. So
`fare_amount` isn't just correlated with duration, it's partly computed from it. Let the fare columns in
and R² jumps from 0.814 to 0.914, and all of it is fake, because at quote time the fare doesn't exist
yet. `tests/test_features.py` asserts this so a future retrain can't quietly undo it.

## Notebooks

Paired `.py` / `.ipynb` through [jupytext](https://jupytext.readthedocs.io/). The `.py` is what you
review, since it diffs as code instead of a wall of JSON. The `.ipynb` carries the executed output.

```bash
uv run jupytext --to notebook --execute notebooks/01_eda.py
```

## Secrets

`.dvc/config` is committed and holds the bucket URL and endpoint. `.dvc/config.local` and `.env` hold
the credentials and are gitignored. The trap is that `dvc remote modify` without `--local` writes your
key straight into the committed file, so `tests/test_repo_hygiene.py` fails the build if that ever
happens. A key leaked to a public repo can't be unleaked.
