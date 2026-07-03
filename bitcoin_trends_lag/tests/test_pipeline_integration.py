"""End-to-end smoke test: run the full analyze() battery (including Granger
causality, which isn't exercised directly by test_lead_lag.py) and check it
doesn't blow up and produces internally consistent output on synthetic data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import align
from src.lead_lag import analyze


def _make_synthetic(true_lag_min: int = 15, n: int = 1440, seed: int = 11):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n, freq="1min", tz="UTC")
    d_interest = rng.normal(0, 0.6, size=n)
    interest = pd.Series(np.cumsum(d_interest), index=idx)
    interest = (interest - interest.min()) + 10
    driver = pd.Series(d_interest, index=idx).shift(true_lag_min).fillna(0)
    noise = rng.normal(0, 0.15, size=n)
    ret = 0.3 * driver.to_numpy() + noise
    price = pd.Series(100 * np.exp(np.cumsum(ret)), index=idx)
    return interest, price


def test_align_series_produces_regular_grid():
    interest, price = _make_synthetic()
    # simulate Trends' coarser native spacing by dropping most rows
    sparse_interest = interest.iloc[::5]
    merged = align.align_series(sparse_interest.to_frame("interest"), price.to_frame("price"))
    assert list(merged.columns) == ["interest", "price"]
    assert (merged.index.to_series().diff().dropna() == pd.Timedelta("1min")).all()
    assert len(merged) > 1000


def test_analyze_runs_end_to_end_and_agrees_with_direction():
    interest, price = _make_synthetic(true_lag_min=15)
    report = analyze(interest, price, geo="US", max_lag_minutes=45, directional_lags_minutes=(0, 15, 30))

    assert report.geo == "US"
    assert abs(report.cross_corr.best_lag_min - 15) <= 10
    assert report.cross_corr.best_corr > 0

    # Granger: trends' own past should help predict price returns more than the reverse,
    # at a short lag, since that's how the synthetic data was constructed.
    row = report.granger[report.granger["lag_steps"] == 3].iloc[0]
    assert row["p_x_causes_y"] < row["p_y_causes_x"]

    assert len(report.directional) == 3
    assert len(report.magnitude) == 3
