"""Validate the lead-lag statistics on synthetic data with a known-true lag.

We can't hit Google Trends / Binance from this sandbox (egress policy blocks
both), so real data isn't available here. These tests instead construct a
series where trends *provably* leads price by a fixed number of minutes and
check that every angle of the analysis recovers that lag / direction. This
is the correctness bar for the pipeline logic itself, independent of whatever
a live run later finds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.lead_lag import (
    cross_correlation,
    directional_accuracy,
    log_returns,
    magnitude_regression,
    make_stationary,
    turning_point_lead_lag,
)

TRUE_LAG_MIN = 20
N_MINUTES = 24 * 60
NOISE_SCALE = 0.15
DRIVER_COEF = 0.3


def _make_synthetic(true_lag_min: int = TRUE_LAG_MIN, n: int = N_MINUTES, seed: int = 42):
    """A continuous (not sparse-event) synthetic scenario.

    Search interest is a random walk; price log-returns are driven by the
    interest *change* true_lag_min earlier, plus noise, at every minute (not
    just at a handful of discrete "spike" moments). This matters for the
    cross-correlation test: with only a handful of independent confirming
    events, a family-wise (max-over-all-tested-lags) permutation null can
    plausibly reproduce an equally strong coincidental alignment purely by
    chance -- which is a legitimate small-sample limitation, not something to
    paper over. Driving the relationship continuously, minute over minute,
    gives enough independent confirming observations for a real effect to
    clear that (correctly conservative) bar.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")

    d_interest = rng.normal(0, 0.6, size=n)
    interest = pd.Series(np.cumsum(d_interest), index=idx)
    interest = interest - interest.min() + 10

    driver = pd.Series(d_interest, index=idx).shift(true_lag_min).fillna(0)
    noise = rng.normal(0, NOISE_SCALE, size=n)
    ret = DRIVER_COEF * driver.to_numpy() + noise
    price = pd.Series(100 * np.exp(np.cumsum(ret)), index=idx)

    return interest, price


def test_make_stationary_rejects_unit_root():
    interest, _ = _make_synthetic()
    stationary, n_diff = make_stationary(interest)
    assert n_diff >= 1  # the random walk itself is non-stationary, needs differencing
    from statsmodels.tsa.stattools import adfuller
    assert adfuller(stationary)[1] < 0.05


def test_cross_correlation_recovers_true_lag():
    interest, price = _make_synthetic()
    result = cross_correlation(interest, log_returns(price), max_lag_min=60, n_perm=200)
    # best lag should be within a small window of the true lag (smoothing/AR noise can shift it a little)
    assert abs(result.best_lag_min - TRUE_LAG_MIN) <= 5
    assert result.best_corr > 0  # interest leads price positively by construction
    assert result.best_p_value < 0.05


def test_directional_accuracy_peaks_near_true_lag():
    interest, price = _make_synthetic()
    accs = {
        lag: directional_accuracy(interest, price, lag_steps=lag).accuracy
        for lag in (0, 10, 20, 30, 45, 60)
    }
    best_lag = max(accs, key=accs.get)
    assert abs(best_lag - TRUE_LAG_MIN) <= 15
    assert accs[best_lag] > 0.55  # meaningfully better than a coin flip


def test_directional_result_significant_at_true_lag():
    interest, price = _make_synthetic()
    res = directional_accuracy(interest, price, lag_steps=TRUE_LAG_MIN)
    assert res.accuracy > 0.5
    assert res.p_value < 0.05


def test_magnitude_regression_positive_slope_near_true_lag():
    interest, price = _make_synthetic()
    res = magnitude_regression(interest, price, lag_steps=TRUE_LAG_MIN)
    assert res.slope > 0
    assert res.p_value < 0.05


def _make_synthetic_clean_spikes(true_lag_min: int = TRUE_LAG_MIN, n: int = N_MINUTES, seed: int = 3):
    """A cleaner scenario for turning-point matching: price's shape directly
    mirrors interest's shape shifted by true_lag_min, riding on a slow, small
    independent drift. The cross-correlation/directional/magnitude tests above
    already exercise the more realistic "returns driven by lagged changes"
    construction; this one keeps the injected turning points well above the
    noise floor so the point-process matching logic itself can be checked
    without also fighting noise-induced spurious turning points in a
    integrated-noise price path.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")

    base = np.full(n, 20.0)
    centers = np.linspace(60, n - 60, 5)
    for center in centers:
        width = 8
        base += 30 * np.exp(-0.5 * ((np.arange(n) - center) / width) ** 2)
    interest = pd.Series(base, index=idx).clip(0, 100)

    shifted = interest.shift(true_lag_min).bfill()
    drift = np.cumsum(rng.normal(0, 0.05, size=n))
    noise = rng.normal(0, 0.3, size=n)
    price = pd.Series(100 + 0.3 * shifted.to_numpy() + drift + noise, index=idx)

    return interest, price


def test_turning_point_lead_lag_matches_offset():
    interest, price = _make_synthetic_clean_spikes()
    result = turning_point_lead_lag(
        interest, price,
        smooth_window=5, prominence_x=5, prominence_y=1.0,
        max_offset_minutes=40,
    )
    assert result.match_rate > result.baseline_match_rate
    # matched offsets should cluster near the true lag (allow generous tolerance:
    # turning points are a coarser signal than raw cross-correlation)
    assert abs(result.median_offset_min - TRUE_LAG_MIN) <= 10


def test_zero_relationship_is_not_falsely_detected():
    """Sanity check: independent series should NOT show a significant lead-lag."""
    rng = np.random.default_rng(7)
    n = N_MINUTES
    idx = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    interest = pd.Series(50 + np.cumsum(rng.normal(0, 0.6, size=n)), index=idx)
    interest = interest.clip(0, 100)
    price = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.15, size=n))), index=idx)

    result = cross_correlation(interest, log_returns(price), max_lag_min=60, n_perm=200)
    assert result.best_p_value > 0.01  # should not confidently reject the null on pure noise
