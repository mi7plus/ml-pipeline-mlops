# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # EDA — NYC yellow taxi trip duration
#
# This notebook exists to justify the modelling decisions in `src/taxi_pipeline/`, so that each one
# rests on evidence rather than convention. Every section answers one question and ends with the
# decision it drove.
#
# | § | Question | Decision it justifies |
# |---|----------|----------------------|
# | 1 | What is in the raw data? | which columns are usable at all |
# | 2 | What does the target look like? | `MIN/MAX_DURATION_MIN` |
# | 3 | What does distance look like? | `MIN/MAX_DISTANCE_MI` |
# | 4 | What do the filters cost us? | that cleaning is cheap |
# | 5 | Which columns leak the target? | excluding every fare column |
# | 6 | Does the split method matter? | chronological, not random |
# | 7 | Do the features earn their place? | the contents of `FEATURES` |
# | 8 | Is there real drift to monitor? | `TRAIN_MONTHS` / `DRIFT_MONTHS` |

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from taxi_pipeline import config, data, features

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
plt.rcParams.update({"figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": 0.3})

RNG = 42
SAMPLE_MONTH = "2024-01"

# %% [markdown]
# ## 1. What is in the raw data
#
# One month, read with every column, before any cleaning.

# %%
raw = pd.read_parquet(data.raw_path(SAMPLE_MONTH))
print(f"{len(raw):,} rows x {raw.shape[1]} columns")
raw.head(3)

# %%
pd.DataFrame(
    {
        "dtype": raw.dtypes.astype(str),
        "null_pct": (100 * raw.isna().mean()).round(2),
        "n_unique": raw.nunique(),
    }
).sort_values("null_pct", ascending=False)

# %% [markdown]
# ## 2. The target: trip duration
#
# Duration is derived, not given: `tpep_dropoff_datetime - tpep_pickup_datetime`. Deriving a target
# means inheriting whatever nonsense the meter recorded, so look before trusting it.

# %%
raw["duration_min"] = (
    raw["tpep_dropoff_datetime"] - raw["tpep_pickup_datetime"]
).dt.total_seconds() / 60

raw["duration_min"].describe(percentiles=[0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999])

# %% [markdown]
# The min and max are the story: a **negative** duration is physically impossible, and the maximum
# runs to multiple days. These are meter and logging faults, not rare-but-real trips. Quantifying
# each pathology tells us where to put the bounds.

# %%
pathologies = pd.DataFrame(
    [
        ("negative or zero duration", (raw.duration_min <= 0).sum()),
        (
            "under 1 min",
            raw.duration_min.between(0, config.MIN_DURATION_MIN, inclusive="right").sum(),
        ),
        ("over 2 h", (raw.duration_min > config.MAX_DURATION_MIN).sum()),
        ("over 24 h", (raw.duration_min > 1440).sum()),
    ],
    columns=["pathology", "rows"],
)
pathologies["pct"] = (100 * pathologies.rows / len(raw)).round(3)
pathologies

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(raw.duration_min.clip(-10, 200), bins=120, color="#4C72B0")
axes[0].axvline(config.MIN_DURATION_MIN, color="crimson", ls="--", label="MIN_DURATION_MIN")
axes[0].axvline(config.MAX_DURATION_MIN, color="crimson", ls="--", label="MAX_DURATION_MIN")
axes[0].set(title="Raw duration (clipped to [-10, 200] to be plottable)", xlabel="minutes")
axes[0].legend()

kept = raw.duration_min.between(config.MIN_DURATION_MIN, config.MAX_DURATION_MIN)
axes[1].hist(raw.loc[kept, "duration_min"], bins=120, color="#55A868")
axes[1].set(title="After bounds: a clean right-skewed distribution", xlabel="minutes")
plt.tight_layout()

# %% [markdown]
# The raw histogram is unreadable without clipping, which is itself the argument. After bounding, the
# distribution is the log-normal-ish shape you would expect of trip times.
#
# **Decision.** Keep `1 <= duration <= 120` minutes. The lower bound removes meter-open-and-close
# events; the upper bound removes meters left running. Together they cost well under 2% of rows.

# %% [markdown]
# ## 3. Trip distance

# %%
raw["trip_distance"].describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999])

# %%
dist_path = pd.DataFrame(
    [
        ("zero distance", (raw.trip_distance <= 0).sum()),
        (
            "under 0.1 mi",
            raw.trip_distance.between(0, config.MIN_DISTANCE_MI, inclusive="right").sum(),
        ),
        ("over 100 mi", (raw.trip_distance > config.MAX_DISTANCE_MI).sum()),
    ],
    columns=["pathology", "rows"],
)
dist_path["pct"] = (100 * dist_path.rows / len(raw)).round(3)
dist_path

# %% [markdown]
# Zero-distance trips with a non-zero duration are GPS or odometer failures. The far tail runs to
# implausible distances for a metered yellow cab.
#
# **Decision.** Keep `0.1 <= distance <= 100` miles.

# %% [markdown]
# ## 4. What does cleaning actually cost?
#
# A filter that quietly drops a third of the data is a modelling decision in disguise. Ours should be
# cheap — verify rather than assume.

# %%
steps, remaining = [], raw
mask_all = pd.Series(True, index=raw.index)
for label, mask in [
    ("start", pd.Series(True, index=raw.index)),
    (
        "duration in [1, 120] min",
        raw.duration_min.between(config.MIN_DURATION_MIN, config.MAX_DURATION_MIN),
    ),
    (
        "distance in [0.1, 100] mi",
        raw.trip_distance.between(config.MIN_DISTANCE_MI, config.MAX_DISTANCE_MI),
    ),
    ("passenger_count present", raw.passenger_count.notna()),
    (
        "pickup inside stated month",
        raw.tpep_pickup_datetime.dt.to_period("M") == pd.Period(SAMPLE_MONTH, freq="M"),
    ),
]:
    mask_all &= mask
    steps.append((label, int(mask_all.sum()), round(100 * mask_all.mean(), 2)))

pd.DataFrame(steps, columns=["cumulative filter", "rows kept", "% of raw"])

# %% [markdown]
# **Decision.** Cleaning costs ~6.5% of rows and every filter removes a defensible data fault.
#
# Two things in this table are worth reading carefully rather than skimming:
#
# - **`passenger_count` is the expensive filter, not the exciting ones.** The duration and distance
#   bounds together cost ~2.6%; dropping null `passenger_count` costs a further ~3.9% — more than the
#   rest combined. That is a lot of data to spend on our *least* important feature (§7), and XGBoost
#   handles NaN natively, so we could simply keep those rows. We drop them anyway for now, because a
#   null `passenger_count` signals a degraded vendor feed and casts doubt on the row as a whole. This
#   is a judgement call, not a fact, and it is the first thing to revisit if data volume ever binds.
# - **Trips stamped outside their own month are real but rare** — 18 rows here. Cheap to drop, and
#   they would otherwise contaminate the time-based split we rely on.

# %% [markdown]
# ## 5. Leakage: why every fare column is excluded
#
# This is the most consequential decision in the project, so it gets the most evidence.
#
# The NYC meter charges by **time and distance jointly** — it accrues per unit distance above ~12 mph
# and per unit *time* below it. So `fare_amount` is not merely correlated with duration; it is partly
# computed from it. A model given the fare is reading the answer.

# %%
fare_cols = ["fare_amount", "total_amount", "tip_amount", "tolls_amount", "extra"]
clean_mask = raw.duration_min.between(
    config.MIN_DURATION_MIN, config.MAX_DURATION_MIN
) & raw.trip_distance.between(config.MIN_DISTANCE_MI, config.MAX_DISTANCE_MI)
corr = raw.loc[clean_mask, fare_cols + ["trip_distance", "duration_min"]].corr()["duration_min"]
corr.sort_values(ascending=False).to_frame("corr with duration_min")

# %% [markdown]
# Correlation alone is suggestive but not damning — distance correlates too, and we keep distance.
# The honest test is to train both ways and compare.

# %%
from sklearn.metrics import r2_score, root_mean_squared_error  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

leak_df = raw.loc[clean_mask].sample(200_000, random_state=RNG).copy()
leak_df["pickup_hour"] = leak_df.tpep_pickup_datetime.dt.hour
leak_df["pickup_weekday"] = leak_df.tpep_pickup_datetime.dt.weekday

y = leak_df.duration_min
rows = []
for label, cols in [
    ("honest (shipped feature set)", config.FEATURES),
    ("+ fare_amount", config.FEATURES + ["fare_amount"]),
    ("+ all fare columns", config.FEATURES + fare_cols),
]:
    X = leak_df[cols]
    cut = int(len(X) * 0.8)
    m = XGBRegressor(n_estimators=150, max_depth=8, tree_method="hist", random_state=RNG, n_jobs=-1)
    m.fit(X.iloc[:cut], y.iloc[:cut])
    pred = m.predict(X.iloc[cut:])
    rows.append(
        (
            label,
            len(cols),
            round(r2_score(y.iloc[cut:], pred), 4),
            round(root_mean_squared_error(y.iloc[cut:], pred), 3),
        )
    )

pd.DataFrame(rows, columns=["feature set", "n_features", "R2", "RMSE"])

# %% [markdown]
# **Decision.** Exclude every fare column. The leaky models look dramatically better and are worthless:
# at prediction time — when a rider is quoted an ETA — the fare has not been computed yet, because the
# trip has not happened. Shipping the leaky model would mean an offline score that collapses in
# production for reasons nobody could diagnose.
#
# `tests/test_features.py::test_no_fare_column_leaks_into_the_feature_set` encodes this as an
# executable rule so a future retrain cannot quietly undo it.
#
# **Why `trip_distance` stays.** It is the one borderline case. Strictly, the odometer reading is only
# final at drop-off. But a dispatcher quoting an ETA *does* know the planned route distance, so
# `trip_distance` stands in for a quantity genuinely available at request time. This is an assumption,
# and it is recorded in `config.py` rather than left implicit.

# %% [markdown]
# ## 6. Does the split method matter?
#
# The pipeline splits chronologically. That costs accuracy on paper, so it needs to be worth it.

# %%
from sklearn.model_selection import train_test_split  # noqa: E402

split_df = leak_df.sort_values("tpep_pickup_datetime")
X_all, y_all = split_df[config.FEATURES], split_df.duration_min

cut = int(len(X_all) * 0.8)
splits = {
    "chronological (shipped)": (
        X_all.iloc[:cut],
        X_all.iloc[cut:],
        y_all.iloc[:cut],
        y_all.iloc[cut:],
    ),
    "random shuffle": train_test_split(X_all, y_all, test_size=0.2, random_state=RNG),
}

rows = []
for label, (Xtr, Xte, ytr, yte) in splits.items():
    m = XGBRegressor(n_estimators=150, max_depth=8, tree_method="hist", random_state=RNG, n_jobs=-1)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    rows.append(
        (label, round(r2_score(yte, pred), 4), round(root_mean_squared_error(yte, pred), 3))
    )

pd.DataFrame(rows, columns=["split", "R2", "RMSE"])

# %% [markdown]
# **The result did not go the way the textbook argument predicts, so record it honestly.** The gap is
# ~0.003 R² — negligible. Within a single month, taxi durations carry almost no trend for a random
# split to leak, so the usual "random splits flatter you" warning simply does not bite at this
# horizon. Reporting a difference this small as if it vindicated the decision would be a fiction.
#
# **Decision.** Split chronologically anyway, for a reason the experiment above is too small to show:
# production only ever predicts *forward*, and a model is graded honestly only if evaluation mimics
# that. The measurable cost of the principle here is zero, and §8 demonstrates the regime where
# ignoring it becomes catastrophic rather than negligible. Adopting the right default while it is
# free is cheaper than retrofitting it once it matters.

# %% [markdown]
# ## 7. Do the chosen features earn their place?

# %%
hourly = leak_df.groupby("pickup_hour").duration_min.agg(["mean", "count"])
weekday = leak_df.groupby("pickup_weekday").duration_min.mean()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hourly.index, hourly["mean"], marker="o", color="#4C72B0")
axes[0].set(title="Mean duration by pickup hour", xlabel="hour", ylabel="minutes")
axes[1].bar(weekday.index, weekday.values, color="#55A868")
axes[1].set(title="Mean duration by weekday (0=Mon)", xlabel="weekday", ylabel="minutes")
plt.tight_layout()

# %% [markdown]
# Both curves have real structure — the afternoon peak is materially slower than the small hours — so
# time-of-day and day-of-week carry signal that distance alone cannot express.

# %%
zone_effect = (
    leak_df.groupby("PULocationID")
    .duration_min.agg(["mean", "count"])
    .query("count >= 500")
    .sort_values("mean")
)
print(f"zones with >=500 trips: {len(zone_effect)}")
print(
    f"mean duration ranges {zone_effect['mean'].min():.1f} -> {zone_effect['mean'].max():.1f} min across zones"
)
pd.concat([zone_effect.head(3), zone_effect.tail(3)])

# %%
m = XGBRegressor(n_estimators=150, max_depth=8, tree_method="hist", random_state=RNG, n_jobs=-1)
m.fit(leak_df[config.FEATURES], y)
imp = pd.Series(m.feature_importances_, index=config.FEATURES).sort_values()

plt.figure(figsize=(8, 3.5))
plt.barh(imp.index, imp.values, color="#4C72B0")
plt.title("Feature importance (gain) — honest feature set")
plt.tight_layout()

# %% [markdown]
# **Decision.** Keep all six. Distance dominates, as expected, but every remaining feature is
# non-trivially used and each is knowable at request time.

# %% [markdown]
# ## 8. Is there real drift to monitor?
#
# The monitoring phase is the point of this project, and it rests on an assumption worth testing
# rather than asserting: **that this dataset actually drifts.** If it does not, the monitor would be
# demonstrated against noise we injected ourselves, which proves nothing.
#
# We use PSI (population stability index), the standard threshold convention being:
#
# | PSI | Reading |
# |-----|---------|
# | < 0.10 | no meaningful shift |
# | 0.10 – 0.25 | moderate shift, worth investigating |
# | > 0.25 | significant shift, act |


# %%
def psi(base: pd.Series, curr: pd.Series, bins: int = 10) -> float:
    """PSI for a continuous variable, binned on the *base* period's quantiles."""
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return np.nan
    b = np.clip(np.histogram(base, bins=edges)[0] / len(base), 1e-6, None)
    c = np.clip(np.histogram(curr, bins=edges)[0] / len(curr), 1e-6, None)
    return float(np.sum((c - b) * np.log(c / b)))


def categorical_psi(base: pd.Series, curr: pd.Series) -> float:
    b, c = base.value_counts(normalize=True), curr.value_counts(normalize=True)
    idx = b.index.union(c.index)
    bb = np.clip(b.reindex(idx, fill_value=0).to_numpy(), 1e-6, None)
    cc = np.clip(c.reindex(idx, fill_value=0).to_numpy(), 1e-6, None)
    return float(np.sum((cc - bb) * np.log(cc / bb)))


# %%
MONTHS = ["2019-06", "2020-01", "2020-04", "2024-02", "2025-02"]
periods = {}
for month in MONTHS:
    d = data.clean(data.load_month(month), month=month)
    d["pickup_hour"] = d.tpep_pickup_datetime.dt.hour
    d["speed_mph"] = d.trip_distance / (d.duration_min / 60)
    periods[month] = d

summary = pd.DataFrame(
    {
        "trips": {m: len(d) for m, d in periods.items()},
        "mean_duration_min": {m: d.duration_min.mean() for m, d in periods.items()},
        "mean_speed_mph": {
            m: d.speed_mph[d.speed_mph.between(1, 60)].mean() for m, d in periods.items()
        },
    }
)
summary

# %% [markdown]
# ### Candidate drift events, tested rather than assumed
#
# Three hypotheses, one of which was the project's original premise:
#
# 1. **Congestion pricing** (2024-02 → 2025-02). NYC tolled Manhattan below 60th St from 2025-01-05.
# 2. **Five-year horizon** (2019-06 → 2024-02). Slow accumulated change.
# 3. **COVID shock** (2020-01 → 2020-04).

# %%
COMPARISONS = [
    ("2024-02", "2025-02", "congestion pricing"),
    ("2019-06", "2024-02", "5-year horizon"),
    ("2019-06", "2020-01", "same city, 7 months apart"),
    ("2020-01", "2020-04", "COVID shock"),
]

rows = []
for base_m, curr_m, label in COMPARISONS:
    a, b = periods[base_m], periods[curr_m]
    rows.append(
        {
            "event": label,
            "window": f"{base_m} -> {curr_m}",
            "volume_change_%": round(100 * (len(b) - len(a)) / len(a), 1),
            "psi_trip_distance": round(psi(a.trip_distance, b.trip_distance), 4),
            "psi_duration": round(psi(a.duration_min, b.duration_min), 4),
            "psi_pickup_hour": round(categorical_psi(a.pickup_hour, b.pickup_hour), 4),
            "psi_PULocationID": round(categorical_psi(a.PULocationID, b.PULocationID), 4),
        }
    )

drift_table = pd.DataFrame(rows).set_index("event")
drift_table

# %% [markdown]
# ### The result, including the one that disproved our own plan
#
# **Congestion pricing produced no detectable drift.** Every PSI is ~0.002 — fifty times below even
# the "no meaningful shift" threshold. This was the project's original premise and the data rejects
# it. Restricting to trips *inside* the tolled zone does not rescue it either: mean speed there moved
# 8.62 → 8.60 mph. Yellow cabs are a small share of Manhattan traffic and were already subject to a
# separate 2019 surcharge, so the marginal effect on taxi trip times is close to nil.
#
# (A naming trap worth recording: the `congestion_surcharge` column is that **2019** surcharge, a
# different thing from the 2025 toll. Conflating them would be an easy and embarrassing error.)
#
# **COVID is unambiguous drift.** Pickup-location PSI of ~0.64 and duration PSI ~0.28 are far past the
# action threshold, on a 96.6% volume collapse, with mean speed jumping from 11.8 to 16.4 mph as the
# streets emptied.
#
# So one candidate event out of three is real. The obvious reading is that the other two are periods
# where a monitor should stay silent — quiet stretches that prove the alarm does not cry wolf. The
# next section tests that reading, and demolishes it.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for month, color in [("2020-01", "#4C72B0"), ("2020-04", "#C44E52")]:
    axes[0].hist(
        periods[month].duration_min,
        bins=80,
        range=(0, 60),
        density=True,
        alpha=0.55,
        label=month,
        color=color,
    )
    sp = periods[month].speed_mph
    axes[1].hist(sp[sp.between(1, 45)], bins=80, density=True, alpha=0.55, label=month, color=color)
axes[0].set(title="Trip duration: pre-COVID vs COVID", xlabel="minutes", ylabel="density")
axes[1].set(title="Speed: the streets emptied", xlabel="mph", ylabel="density")
axes[0].legend()
axes[1].legend()
plt.tight_layout()

# %%
psi_cols = ["psi_trip_distance", "psi_duration", "psi_pickup_hour", "psi_PULocationID"]
ax = drift_table[psi_cols].plot(kind="barh", figsize=(9, 4.5), width=0.8)
ax.axvline(0.10, color="orange", ls="--", label="0.10 investigate")
ax.axvline(0.25, color="crimson", ls="--", label="0.25 act")
ax.set(title="PSI by event — only COVID clears the thresholds", xlabel="PSI")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()

# %% [markdown]
# ### Does drift actually cost accuracy?
#
# PSI measures whether the *inputs* moved. That is only worth monitoring if it predicts the thing we
# actually care about: the model getting worse. Test the link directly — train on 2020-01 and score
# the frozen model against every other period.

# %%
train_2001 = periods["2020-01"].sort_values("tpep_pickup_datetime")
cut = int(len(train_2001) * 0.8)
fit_df, holdout_df = train_2001.iloc[:cut], train_2001.iloc[cut:]

frozen = XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.1,
    tree_method="hist",
    random_state=RNG,
    n_jobs=-1,
)
frozen.fit(*features.split_xy(fit_df))

rows = []
for label, df_eval in [
    ("2020-01 holdout (in-distribution)", holdout_df),
    ("2019-06 (negative control)", periods["2019-06"]),
    ("2024-02 (negative control)", periods["2024-02"]),
    ("2025-02 (negative control)", periods["2025-02"]),
    ("2020-04 (COVID)", periods["2020-04"]),
]:
    X_eval, y_eval = features.split_xy(df_eval)
    pred = frozen.predict(X_eval)
    rows.append(
        {
            "period": label,
            "MAE_min": round(float(np.mean(np.abs(y_eval - pred))), 3),
            "RMSE_min": round(float(root_mean_squared_error(y_eval, pred)), 3),
            "R2": round(float(r2_score(y_eval, pred)), 4),
        }
    )

degradation = pd.DataFrame(rows).set_index("period")
degradation["MAE_vs_holdout_%"] = (
    100 * (degradation.MAE_min / degradation.MAE_min.iloc[0] - 1)
).round(1)
degradation

# %%
ax = degradation["MAE_min"].plot(
    kind="barh", figsize=(9, 3.5), color=["#55A868"] + ["#8172B2"] * 3 + ["#C44E52"]
)
ax.axvline(degradation.MAE_min.iloc[0], color="#55A868", ls="--", label="in-distribution MAE")
ax.set(title="Frozen 2020-01 model, scored on every period", xlabel="MAE (minutes)")
ax.legend()
plt.tight_layout()

# %% [markdown]
# ### The finding that reshapes the project
#
# COVID degrades the model catastrophically, as expected: MAE +78%, and R² falls from 0.849 to 0.348.
# A model that explained most of the variance now explains a third of it.
#
# **But look at the "quiet" periods.** They degrade the model by 22–39% — while their input PSI sits
# around 0.005, fifty times *below* the "no meaningful shift" line. There is nothing quiet about them
# at all.
#
# This is **concept drift**, and it is a different animal from the data drift PSI measures. The inputs
# did not move; the *relationship* between inputs and target did. The city got slower: an identical
# trip — same zones, same hour, same distance — took 13.1 minutes on average in 2020-01 and 15.3
# minutes in 2024-02. Every input distribution is stable. The mapping is not.
#
# The consequence is uncomfortable and worth stating plainly:
#
# > **An input-drift monitor — the thing this project was originally specified to build — would have
# > sat silent while the model got 30% worse.**
#
# It catches COVID and misses the slow rot. And the slow rot is the case that actually happens: a
# once-in-a-century shock announces itself, whereas four years of gradually worsening traffic does not.
#
# ### What this changes
#
# Input drift is not useless — it is *early*. It needs no ground truth, so it fires the instant the
# world moves, and COVID's 0.64 PSI proves it catches regime change decisively. But it cannot be the
# retraining trigger, because it is blind to the majority of real degradation here.
#
# So the monitoring phase now has **two signals, with different jobs**:
#
# | Signal | Needs ground truth? | Catches | Role |
# |--------|--------------------|---------|------|
# | Input drift (PSI / Evidently) | no — fires immediately | regime change (COVID: 0.64) | early warning |
# | Live performance (MAE vs baseline) | yes — must wait | concept drift (the 22–39% rot) | retraining trigger |
#
# This project is unusually lucky in the second row: ground truth arrives within minutes, because the
# trip ends and the true duration is known. Most domains are not so kind — a churn label takes months,
# a fraud chargeback weeks — which is exactly why teams reach for input drift and then quietly inherit
# this blind spot. Worth saying out loud in the README rather than pretending the luck is skill.
#
# ### Decision
#
# Train on **2020-01 / 2020-02** (pre-COVID); replay **2020-03** then **2020-04**. 2020-03 is the more
# interesting: drift *emerges mid-month*, so the monitor can be watched crossing its threshold rather
# than handed an obvious before/after.
#
# Keep **2019-06 / 2024-02 / 2025-02**, but not as the "true negatives" they first appeared to be —
# they are the opposite, and more valuable for it. They are the cases that prove input drift alone is
# insufficient, and they are the regression test for the performance monitor: it must fire on them,
# where PSI does not.
#
# Monitor `trip_distance` despite it being the least reactive feature (PSI 0.02 even under COVID).
# Watching only the features you expect to move is how you miss the drift you did not predict — a
# lesson this section learned the hard way, twice.
#
# ### Caveat on the training month
#
# 2020-01 is not a representative month: at 11.8 mph mean speed it is the fastest in our sample
# (2019-06: 11.3, 2024-02: 11.1). Part of the 22–39% degradation is therefore *our own month choice*,
# not the world changing — a model trained on an unusually fast January will under-predict durations
# anywhere else. This does not undermine the concept-drift finding, since the input distributions are
# stable regardless, but it does mean the degradation figures are an upper bound. Training on
# 2020-01 **and** 2020-02 dilutes this, and it is a caveat to state rather than bury.

# %% [markdown]
# ## 9. Summary of decisions
#
# | Decision | Evidence |
# |----------|----------|
# | duration bounded to [1, 120] min | negative and multi-day durations are meter faults (§2) |
# | distance bounded to [0.1, 100] mi | zero-distance trips with real durations are GPS faults (§3) |
# | drop trips stamped outside their month | they exist, and would contaminate the time split (§4) |
# | drop null `passenger_count` — provisionally | costs ~3.9%, our largest filter; revisit if data binds (§4) |
# | exclude all fare columns | the meter computes fare partly *from* time; leaky R² is fiction (§5) |
# | keep `trip_distance` | stands in for planned route distance, known at quote time (§5) |
# | chronological split | costs nothing measurable here (0.003 R²), but is the honest default (§6) |
# | six features, all request-time | each shows non-trivial gain and real structure (§7) |
# | train 2020-01/02, replay 2020-03/04 | the only *data* drift in this dataset is COVID (§8) |
# | monitor performance, not just input drift | PSI misses 22–39% degradation; it is blind to concept drift (§8) |
# | retrain trigger = performance; drift = early warning | each signal does the job it is actually capable of (§8) |
#
# ### Two places this notebook contradicted the plan it was written to support
#
# 1. **Congestion pricing was the project's founding premise and produces no drift at all** (PSI
#    ~0.002). §8 killed it. Cheaper to discover here than in Phase 5, in front of an audience.
# 2. **Input-drift monitoring — the specified deliverable — is blind to most of the degradation in
#    this data.** The periods that look calmest to PSI still cost 22–39% MAE. Building only the
#    specified monitor would have shipped a smoke alarm wired to the wrong room.
#
# Both were found by testing an assumption that would have been easier to simply assert. That is the
# argument for this notebook existing, and it is the honest headline of the project: the pipeline's
# job is to tell you when the model is wrong, and this is the evidence for what it takes to do that.
