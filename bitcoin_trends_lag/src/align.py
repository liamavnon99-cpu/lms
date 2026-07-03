"""Align a Trends interest series and a price series onto a common time grid."""
from __future__ import annotations

import pandas as pd


def align_series(
    trends: pd.DataFrame,
    prices: pd.DataFrame,
    freq: str = "1min",
    max_gap: str = "15min",
) -> pd.DataFrame:
    """Resample both inputs onto a shared regular grid and inner-join them.

    Trends data (~1-8 min native spacing depending on the window requested)
    and price data (1-min candles) rarely land on identical timestamps, so
    both are resampled to `freq` with time-based linear interpolation. Gaps
    longer than `max_gap` are left as NaN rather than interpolated across,
    to avoid manufacturing a relationship out of a stale value spanning e.g.
    an outage.

    Returns a DataFrame indexed by timestamp with columns ["interest", "price"].
    """
    t = trends.sort_index()
    p = prices.sort_index()

    t = t[~t.index.duplicated(keep="last")]
    p = p[~p.index.duplicated(keep="last")]

    t_grid = t.resample(freq).mean().interpolate(method="time", limit=_limit_periods(max_gap, freq))
    p_grid = p.resample(freq).mean().interpolate(method="time", limit=_limit_periods(max_gap, freq))

    merged = t_grid.join(p_grid, how="inner").dropna()
    return merged


def _limit_periods(max_gap: str, freq: str) -> int:
    return max(1, int(pd.Timedelta(max_gap) / pd.Timedelta(freq)))
