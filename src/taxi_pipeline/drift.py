"""Distribution-shift statistics.

Implemented here rather than pulled from Evidently, for three reasons: the two-signal
design in monitor.py is not something a drift library does out of the box; PSI is
twenty lines, and a threshold you cannot derive is a threshold you cannot defend in an
incident review; and it keeps the serving image free of a heavy dependency whose API
turns over quickly. Evidently would be the right call the moment this needs a hosted
dashboard rather than a number and a decision.

**These statistics answer "did the inputs move?" and nothing else.** They are blind to
concept drift, where the inputs hold still and the mapping to the target changes. The
EDA measured exactly that: 22-39% MAE degradation at PSI ~0.005. Read monitor.py before
trusting any number in this module to mean the model is fine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# The conventional PSI reading, quoted everywhere: <0.10 stable, >0.25 act.
#
# **These numbers are unusable on their own, and this project measured why.** The
# convention tacitly assumes roughly ten bins and a large sample. Applied to a
# 218-category feature over a 1200-row window, the *noise floor* -- the PSI you get
# sampling the reference against itself, with no drift whatsoever -- has a median of
# 0.248. Half of all perfectly healthy windows would clear the "take action" line.
#
#   feature       categories   median null PSI @ n=1200 / 5000 / 20000
#   DOLocationID         218   0.248 / 0.061 / 0.014
#   PULocationID         129   0.134 / 0.035 / 0.008
#   pickup_hour           24   0.020 / 0.005 / 0.001
#   trip_distance   (10 bins)  0.007 / 0.002 / 0.000
#
# So the convention is kept only as a *floor on practical significance* -- how much
# shift is worth a human's attention -- and combined with an empirically derived noise
# floor via `calibrated_threshold`. Neither alone is sufficient: the convention alone
# cries wolf on small windows, and the empirical floor alone would alarm on trivia once
# the window is large enough to resolve it.
PSI_NO_SHIFT = 0.10
PSI_SIGNIFICANT = 0.25

_EPSILON = 1e-6


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    threshold: float
    ks_statistic: float | None
    ks_pvalue: float | None

    @property
    def drifted(self) -> bool:
        return not np.isnan(self.psi) and self.psi >= self.threshold

    @property
    def severity(self) -> str:
        if self.drifted:
            return "significant"
        if not np.isnan(self.psi) and self.psi >= self.threshold * 0.5:
            return "moderate"
        return "none"


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population stability index for a continuous variable.

    Bins are cut on the *reference* quantiles, not the combined data: the question is
    how far current has moved from the distribution the model was trained on, so the
    reference has to define the yardstick. Re-binning on current data would let the
    yardstick move with the thing it is measuring.
    """
    reference = pd.Series(reference).dropna()
    current = pd.Series(current).dropna()
    if len(reference) == 0 or len(current) == 0:
        return float("nan")

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        # Too few distinct values to bin meaningfully -- e.g. a constant column.
        return float("nan")
    # Open the outer edges so current values outside the reference range are counted
    # rather than silently dropped. Those are precisely the interesting ones.
    edges[0], edges[-1] = -np.inf, np.inf

    ref_pct = np.clip(np.histogram(reference, bins=edges)[0] / len(reference), _EPSILON, None)
    cur_pct = np.clip(np.histogram(current, bins=edges)[0] / len(current), _EPSILON, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """PSI over discrete categories, e.g. a zone id.

    Zone ids are numbers but not quantities -- zone 200 is not twice zone 100 -- so
    quantile binning them would be meaningless. Categories get compared directly.
    """
    reference, current = pd.Series(reference).dropna(), pd.Series(current).dropna()
    if len(reference) == 0 or len(current) == 0:
        return float("nan")

    ref_counts = reference.value_counts(normalize=True)
    cur_counts = current.value_counts(normalize=True)
    index = ref_counts.index.union(cur_counts.index)
    ref_pct = np.clip(ref_counts.reindex(index, fill_value=0).to_numpy(), _EPSILON, None)
    cur_pct = np.clip(cur_counts.reindex(index, fill_value=0).to_numpy(), _EPSILON, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """Kolmogorov-Smirnov, reported alongside PSI as a second opinion.

    KS is more sensitive than PSI, and its p-value is close to useless at production
    sample sizes -- with a hundred thousand rows, a difference too small to matter is
    still "significant". The statistic itself (0 to 1, an effect size) is the part worth
    reading. It is here because PSI's binning can hide a shift *within* a bin, which KS
    would catch.
    """
    reference, current = pd.Series(reference).dropna(), pd.Series(current).dropna()
    if len(reference) < 2 or len(current) < 2:
        return float("nan"), float("nan")
    result = stats.ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)


def null_psi(
    reference: pd.Series,
    n: int,
    *,
    is_categorical: bool,
    percentile: float = 99.0,
    iterations: int = 40,
    seed: int = 0,
) -> float:
    """The PSI this feature produces at sample size `n` when nothing has drifted.

    Resamples the reference against itself, so every value returned is pure sampling
    noise by construction. The requested percentile of that distribution is the level a
    real signal has to clear to be distinguishable from noise.

    This is what makes a threshold defensible. "PSI exceeded 0.25" invites the question
    "so what?"; "PSI exceeded the 99th percentile of what this feature does at this
    sample size when nothing is wrong" answers it.
    """
    reference = pd.Series(reference).dropna()
    if len(reference) < 2 or n < 2:
        return float("nan")

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(iterations):
        sample = reference.sample(n, replace=True, random_state=int(rng.integers(2**31)))
        score = categorical_psi(reference, sample) if is_categorical else psi(reference, sample)
        if not np.isnan(score):
            scores.append(score)
    return float(np.percentile(scores, percentile)) if scores else float("nan")


def calibrated_threshold(
    reference: pd.Series,
    n: int,
    *,
    is_categorical: bool,
    convention: float = PSI_SIGNIFICANT,
    **kwargs,
) -> float:
    """Combine the practical-significance convention with the measured noise floor.

    Take the larger of the two, because each guards against a different failure:

    - The **noise floor** stops false alarms. A 218-category feature over a small
      window has a null median PSI of ~0.25; alerting at the convention there means
      alerting on nothing, repeatedly, until everyone ignores the alerts.
    - The **convention** stops alarming on trivia. With a large enough window the noise
      floor drops to ~0.01, and a shift that small is statistically real but practically
      meaningless -- the same trap as a KS p-value at production sample sizes.
    """
    floor = null_psi(reference, n, is_categorical=is_categorical, **kwargs)
    if np.isnan(floor):
        return convention
    return max(convention, floor)


def compare(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    categorical: set[str] | None = None,
    convention: float = PSI_SIGNIFICANT,
    calibrate: bool = True,
) -> list[FeatureDrift]:
    """Drift for every column the two frames share, each against its own threshold.

    Thresholds are per-feature because the noise floor depends on cardinality: at the
    same window size, `trip_distance` resolves a 0.02 shift while `DOLocationID` cannot
    distinguish 0.24 from nothing. One global threshold would be wrong for both.
    """
    categorical = categorical or set()
    n = len(current)
    out: list[FeatureDrift] = []

    for column in reference.columns:
        if column not in current.columns:
            continue
        is_cat = column in categorical
        threshold = (
            calibrated_threshold(reference[column], n, is_categorical=is_cat, convention=convention)
            if calibrate
            else convention
        )
        if is_cat:
            score, stat, pvalue = categorical_psi(reference[column], current[column]), None, None
        else:
            score = psi(reference[column], current[column])
            stat, pvalue = ks_test(reference[column], current[column])
        out.append(FeatureDrift(column, score, threshold, stat, pvalue))

    # Rank by how far each feature clears its own threshold, not by raw PSI: a PSI of
    # 0.26 against a 0.31 noise floor is quieter than 0.05 against a 0.02 one.
    def exceedance(d: FeatureDrift) -> float:
        if np.isnan(d.psi) or d.threshold <= 0:
            return -np.inf
        return d.psi / d.threshold

    return sorted(out, key=exceedance, reverse=True)
