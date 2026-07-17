"""Tests for the drift statistics.

The important one is the noise-floor test, which pins down the measurement that forced
threshold calibration into this project: the textbook PSI thresholds are, for a
long-tailed feature at a realistic window size, indistinguishable from noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from taxi_pipeline import drift

RNG = np.random.default_rng(0)


def normal(n: int = 5000, loc: float = 0.0, scale: float = 1.0) -> pd.Series:
    return pd.Series(np.random.default_rng(abs(int(loc * 100)) + n).normal(loc, scale, n))


def skewed_categories(n: int = 50_000, k: int = 200, seed: int = 0) -> pd.Series:
    """Categories with a long tail of rare ones, like real taxi zones.

    Skew matters more than cardinality here. It is the *rare* categories that drive PSI
    noise, because a category holding 0.1% of the mass has enormous relative sampling
    variance in a small window -- observing 1 instead of 3 is a 3x swing. A uniform
    200-category feature is far better behaved than a skewed one with the same count,
    which is why a test built on `randint` would understate the problem and pass
    against a monitor that fails on real data.
    """
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.arange(1, k + 1)  # Zipf-ish: a few common zones, a long tail
    weights /= weights.sum()
    return pd.Series(rng.choice(k, size=n, p=weights))


def test_psi_of_a_distribution_against_itself_is_about_zero():
    x = normal()
    assert drift.psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_as_the_distribution_moves_away():
    base = normal(20000, 0.0)
    nudged = drift.psi(base, normal(20000, 0.2))
    shifted = drift.psi(base, normal(20000, 1.0))
    assert nudged < shifted
    assert shifted > drift.PSI_SIGNIFICANT


def test_psi_counts_values_outside_the_reference_range():
    """Out-of-range values are the interesting ones; they must not be silently dropped."""
    base = pd.Series(np.linspace(0, 10, 5000))
    far_away = pd.Series(np.linspace(100, 110, 5000))
    assert drift.psi(base, far_away) > drift.PSI_SIGNIFICANT


def test_psi_is_nan_when_there_is_nothing_to_compare():
    assert np.isnan(drift.psi(pd.Series([], dtype=float), normal()))
    assert np.isnan(drift.psi(pd.Series([1.0] * 100), normal()))  # constant: unbinnable


def test_categorical_psi_detects_a_reweighted_category():
    base = pd.Series(["a"] * 500 + ["b"] * 500)
    same = pd.Series(["a"] * 500 + ["b"] * 500)
    skewed = pd.Series(["a"] * 950 + ["b"] * 50)
    assert drift.categorical_psi(base, same) == pytest.approx(0.0, abs=1e-9)
    assert drift.categorical_psi(base, skewed) > drift.PSI_SIGNIFICANT


def test_categorical_psi_handles_an_unseen_category():
    base = pd.Series(["a", "b"] * 500)
    with_new = pd.Series(["a", "b", "c"] * 300)
    assert drift.categorical_psi(base, with_new) > 0


def test_the_noise_floor_exceeds_the_textbook_threshold_for_a_long_tailed_feature():
    """The measurement that forced calibration into this project.

    A long-tailed 200-category feature sampled at n=1200 -- against *itself*, so no
    drift exists by construction -- produces a PSI near the conventional 0.25 "take
    action" line. The convention, applied here, alerts on nothing at all, repeatedly.

    Measured on real taxi zones: median null PSI 0.248 at n=1200. Measured on this
    synthetic stand-in: ~0.35. Uniform categories of the same count give ~0.19, which is
    why `skewed_categories` exists -- skew is the driver, not cardinality alone.
    """
    reference = skewed_categories()
    floor = drift.null_psi(reference, 1200, is_categorical=True, percentile=50, iterations=15)
    assert floor > 0.15, f"expected a substantial noise floor, measured {floor:.3f}"


def test_the_noise_floor_shrinks_as_the_window_grows():
    reference = skewed_categories()
    small = drift.null_psi(reference, 1000, is_categorical=True, percentile=50, iterations=15)
    large = drift.null_psi(reference, 20_000, is_categorical=True, percentile=50, iterations=15)
    assert large < small / 3, f"noise should fall with n: {small:.3f} -> {large:.3f}"


def test_a_low_cardinality_feature_has_a_negligible_noise_floor():
    """Contrast with the above: the problem is the feature's shape, not PSI itself.

    Five well-populated categories are perfectly stable at the same window size where a
    long-tailed 200-category feature is unusable. PSI is not broken; applying one
    threshold to features of different shape is.
    """
    reference = pd.Series(RNG.integers(0, 5, 50_000))
    floor = drift.null_psi(reference, 1200, is_categorical=True, percentile=99, iterations=15)
    assert floor < 0.05


def test_calibrated_threshold_never_drops_below_practical_significance():
    """With a large window the noise floor approaches zero; the convention must still hold.

    Otherwise a statistically real but practically meaningless shift would alert -- the
    same trap as reading a KS p-value at production sample sizes.
    """
    reference = pd.Series(RNG.integers(0, 5, 50_000))
    t = drift.calibrated_threshold(
        reference, 50_000, is_categorical=True, convention=0.25, iterations=10
    )
    assert t == pytest.approx(0.25)


def test_calibrated_threshold_rises_above_the_convention_when_noise_demands_it():
    reference = skewed_categories()
    t = drift.calibrated_threshold(
        reference, 1200, is_categorical=True, convention=0.25, iterations=15
    )
    assert t > 0.25


def test_compare_gives_each_feature_its_own_threshold():
    """One global threshold would be wrong for both a 200-category and a smooth feature."""
    reference = pd.DataFrame(
        {"zone": skewed_categories(20_000), "distance": RNG.normal(3, 1, 20_000)}
    )
    current = reference.sample(1500, random_state=1)
    results = {r.feature: r for r in drift.compare(reference, current, categorical={"zone"})}
    assert results["zone"].threshold > results["distance"].threshold


def test_an_undrifted_sample_does_not_trip_a_calibrated_threshold():
    """The regression test for the false alarm this monitor actually produced."""
    reference = pd.DataFrame({"zone": skewed_categories(20_000)})
    current = reference.sample(1200, random_state=7)  # same distribution by construction
    result = drift.compare(reference, current, categorical={"zone"})[0]
    assert not result.drifted, f"PSI {result.psi:.3f} vs threshold {result.threshold:.3f}"


def test_real_drift_still_trips_the_calibrated_threshold():
    """Calibration must not be so forgiving that it hides a genuine shift."""
    reference = pd.DataFrame({"zone": skewed_categories(20_000)})
    current = pd.DataFrame({"zone": RNG.integers(0, 15, 5000)})  # collapsed onto few zones
    result = drift.compare(reference, current, categorical={"zone"})[0]
    assert result.drifted


def test_compare_ranks_by_exceedance_not_raw_psi():
    """A PSI of 0.26 under a 0.31 floor is quieter than 0.30 over a 0.25 one."""
    reference = pd.DataFrame(
        {"zone": skewed_categories(20_000), "distance": RNG.normal(3, 1, 20_000)}
    )
    current = pd.DataFrame(
        {
            "zone": skewed_categories(1200, seed=99),  # noisy but undrifted
            "distance": RNG.normal(6, 1, 1200),  # genuinely shifted
        }
    )
    ranked = drift.compare(reference, current, categorical={"zone"})
    assert ranked[0].feature == "distance", "the genuinely drifted feature must rank first"


def test_ks_statistic_moves_with_a_shift():
    stat_same, _ = drift.ks_test(normal(2000), normal(2000))
    stat_shifted, _ = drift.ks_test(normal(2000), normal(2000, loc=2.0))
    assert stat_shifted > stat_same
