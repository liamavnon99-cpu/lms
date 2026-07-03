"""Lead-lag analysis between a Google Trends interest series and a price series.

Covers four complementary angles, since a real relationship could show up in
any one of them without showing up in the others:

  1. Cross-correlation of changes  -- linear, signed relationship at each lag.
  2. Granger causality             -- does x's past improve prediction of y
                                       beyond y's own past (and vice versa)?
  3. Directional accuracy          -- does the sign of a trend move predict
                                       the sign of the subsequent price move?
  4. Magnitude regression          -- do bigger search-interest spikes precede
                                       bigger price moves?
  5. Turning-point matching        -- do inflections (local peaks/troughs) in
                                       one series consistently precede
                                       inflections in the other by a stable
                                       offset ("inflection-based" lead-lag)?

All lags are reported in minutes, positive lag meaning "trends leads price by
this many minutes" (trends at time t predicts price at time t + lag).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, grangercausalitytests


# ---------------------------------------------------------------- utilities

def log_returns(price: pd.Series) -> pd.Series:
    return np.log(price).diff()


def make_stationary(series: pd.Series, max_diff: int = 2, alpha: float = 0.05) -> tuple[pd.Series, int]:
    """Difference `series` until the ADF test rejects a unit root (or max_diff hit).

    Returns the (possibly differenced) series and the number of differences applied.
    """
    s = series.dropna()
    for d in range(max_diff + 1):
        if len(s) < 10:
            break
        pval = adfuller(s, autolag="AIC")[1]
        if pval < alpha:
            return s, d
        s = s.diff().dropna()
    return s, max_diff


# ------------------------------------------------------------ cross-correlation

@dataclass
class CrossCorrResult:
    table: pd.DataFrame  # columns: lag_min, corr, p_value_pointwise, p_value_fdr
    best_lag_min: int
    best_corr: float
    best_p_value: float  # global, family-wise p-value for the best lag (see below)


def _row_corr(a: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Correlate a fixed 1-D vector `a` against every row of a 2-D array `rows`."""
    a_c = a - a.mean()
    rows_c = rows - rows.mean(axis=1, keepdims=True)
    num = rows_c @ a_c
    denom = np.sqrt((a_c ** 2).sum()) * np.sqrt((rows_c ** 2).sum(axis=1))
    denom = np.where(denom == 0, np.nan, denom)
    return num / denom


def cross_correlation(
    x: pd.Series,
    y: pd.Series,
    max_lag_min: int,
    freq_minutes: float = 1.0,
    n_perm: int = 500,
    random_state: int = 0,
) -> CrossCorrResult:
    """Cross-correlate stationary versions of x and y across a symmetric lag window.

    Positive lag: x leads y (x shifted forward is compared to y), i.e. corr(x[t], y[t+lag]).

    Significance for the *reported best lag* uses a global, max-statistic
    circular-shift permutation test: each permutation draws one random
    circular shift of the full y series, recomputes the entire cross-
    correlation curve against it, and keeps that curve's max |corr| across
    all tested lags. Comparing the observed best |corr| to the distribution
    of these per-permutation maxima gives a p-value that already accounts for
    having scanned `2*max_lag_steps+1` lags and cherry-picked the strongest
    one -- running a separate local permutation test per lag (even with a
    BH-FDR correction afterwards) understates how easily *some* lag reaches a
    given correlation purely by chance when dozens of lags are tried.
    The per-lag `p_value_pointwise`/`p_value_fdr` columns are kept for
    plotting/diagnostics only; treat `best_p_value` as the headline number.
    """
    xs, _ = make_stationary(x)
    ys, _ = make_stationary(y)
    df = pd.concat([xs.rename("x"), ys.rename("y")], axis=1).dropna()
    if len(df) < 20:
        raise ValueError("not enough overlapping data after differencing to cross-correlate")

    max_lag_steps = max(1, int(round(max_lag_min / freq_minutes)))
    xv = df["x"].to_numpy()
    yv = df["y"].to_numpy()
    n = len(df)
    lags = list(range(-max_lag_steps, max_lag_steps + 1))

    rng = np.random.default_rng(random_state)
    shifts = rng.integers(1, n, size=n_perm)
    perm_y = np.stack([np.roll(yv, s) for s in shifts])  # (n_perm, n)

    observed = np.full(len(lags), np.nan)
    null_matrix = np.full((n_perm, len(lags)), np.nan)
    for li, lag in enumerate(lags):
        if lag >= 0:
            a = xv[: n - lag] if lag > 0 else xv
            b = yv[lag:] if lag > 0 else yv
            b_perm = perm_y[:, lag:] if lag > 0 else perm_y
        else:
            a = xv[-lag:]
            b = yv[: n + lag]
            b_perm = perm_y[:, : n + lag]
        if len(a) < 10:
            continue
        observed[li] = np.corrcoef(a, b)[0, 1]
        null_matrix[:, li] = _row_corr(a, b_perm)

    valid = ~np.isnan(observed)
    best_idx = np.nanargmax(np.abs(observed))
    best_corr = float(observed[best_idx])
    best_lag_min = int(lags[best_idx] * freq_minutes)

    max_abs_null = np.nanmax(np.abs(null_matrix[:, valid]), axis=1)
    best_p_value = float(np.mean(max_abs_null >= abs(best_corr)))

    pointwise_p = np.mean(np.abs(null_matrix) >= np.abs(observed)[None, :], axis=0)
    table = pd.DataFrame({
        "lag_min": [l * freq_minutes for l in lags],
        "corr": observed,
        "p_value_pointwise": pointwise_p,
    })
    table["p_value_fdr"] = multipletests(table["p_value_pointwise"].fillna(1.0), method="fdr_bh")[1]

    return CrossCorrResult(
        table=table,
        best_lag_min=best_lag_min,
        best_corr=best_corr,
        best_p_value=best_p_value,
    )


# -------------------------------------------------------------- granger causality

def granger_causality(
    x: pd.Series,
    y: pd.Series,
    max_lag_steps: int,
) -> pd.DataFrame:
    """Two-directional Granger causality test on stationary versions of x, y.

    Returns a DataFrame with one row per lag and columns for the p-value of
    "x Granger-causes y" and "y Granger-causes x" (ssr F-test).
    """
    xs, _ = make_stationary(x)
    ys, _ = make_stationary(y)
    df = pd.concat([xs.rename("x"), ys.rename("y")], axis=1).dropna()
    if len(df) < 5 * max_lag_steps + 10:
        raise ValueError("not enough data for the requested Granger max lag")

    def _pvals(data: pd.DataFrame) -> list[float]:
        res = grangercausalitytests(data, maxlag=max_lag_steps)
        return [res[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag_steps + 1)]

    x_causes_y = _pvals(df[["y", "x"]])  # statsmodels: first col caused by second
    y_causes_x = _pvals(df[["x", "y"]])

    out = pd.DataFrame({
        "lag_steps": range(1, max_lag_steps + 1),
        "p_x_causes_y": x_causes_y,
        "p_y_causes_x": y_causes_x,
    })
    out["p_x_causes_y_fdr"] = multipletests(out["p_x_causes_y"], method="fdr_bh")[1]
    out["p_y_causes_x_fdr"] = multipletests(out["p_y_causes_x"], method="fdr_bh")[1]
    return out


# ------------------------------------------------------------- directional test

@dataclass
class DirectionalResult:
    lag_min: int
    n: int
    matches: int
    accuracy: float
    p_value: float  # two-sided binomial test vs 50%


def directional_accuracy(x: pd.Series, y: pd.Series, lag_steps: int) -> DirectionalResult:
    """Does sign(diff(x)) at t predict sign(diff(y)) at t+lag?"""
    dx = np.sign(x.diff())
    dy = np.sign(y.diff())
    df = pd.concat([dx.rename("dx"), dy.rename("dy")], axis=1).dropna()
    df = df[(df["dx"] != 0) & (df["dy"] != 0)]

    if lag_steps > 0:
        a = df["dx"].iloc[: len(df) - lag_steps].to_numpy()
        b = df["dy"].iloc[lag_steps:].to_numpy()
    elif lag_steps < 0:
        a = df["dx"].iloc[-lag_steps:].to_numpy()
        b = df["dy"].iloc[: len(df) + lag_steps].to_numpy()
    else:
        a = df["dx"].to_numpy()
        b = df["dy"].to_numpy()

    n = len(a)
    matches = int(np.sum(a == b))
    accuracy = matches / n if n else float("nan")
    p = stats.binomtest(matches, n, p=0.5).pvalue if n else float("nan")
    return DirectionalResult(lag_min=lag_steps, n=n, matches=matches, accuracy=accuracy, p_value=p)


# --------------------------------------------------------------- magnitude test

@dataclass
class MagnitudeResult:
    lag_min: int
    slope: float
    r_squared: float
    p_value: float


def magnitude_regression(x: pd.Series, y: pd.Series, lag_steps: int) -> MagnitudeResult:
    """Regress |y return| at t+lag on |x change| (z-scored) at t.

    Tests whether *bigger* search-interest spikes precede *bigger* price moves,
    independent of direction.
    """
    dx = x.diff()
    dy = log_returns(y)  # returns, not raw price diffs: diff(price) scales with price
                         # *level*, which can drift a lot over the window and swamps
                         # the regression with heteroscedastic noise unrelated to lag
    dx_mag = ((dx - dx.mean()) / dx.std()).abs()
    dy_mag = dy.abs()
    df = pd.concat([dx_mag.rename("dx"), dy_mag.rename("dy")], axis=1).dropna()

    if lag_steps > 0:
        a = df["dx"].iloc[: len(df) - lag_steps].to_numpy()
        b = df["dy"].iloc[lag_steps:].to_numpy()
    elif lag_steps < 0:
        a = df["dx"].iloc[-lag_steps:].to_numpy()
        b = df["dy"].iloc[: len(df) + lag_steps].to_numpy()
    else:
        a = df["dx"].to_numpy()
        b = df["dy"].to_numpy()

    res = stats.linregress(a, b)
    return MagnitudeResult(lag_min=lag_steps, slope=res.slope, r_squared=res.rvalue ** 2, p_value=res.pvalue)


# ------------------------------------------------------------ turning points

def find_turning_points(series: pd.Series, smooth_window: int, prominence: float) -> pd.DataFrame:
    """Locate local peaks and troughs in a smoothed version of `series`.

    Returns a DataFrame with columns ["timestamp", "kind"] where kind is
    "peak" or "trough", sorted by time.
    """
    smoothed = series.rolling(smooth_window, center=True, min_periods=1).mean()
    values = smoothed.to_numpy()
    peak_idx, _ = find_peaks(values, prominence=prominence)
    trough_idx, _ = find_peaks(-values, prominence=prominence)

    rows = [{"timestamp": series.index[i], "kind": "peak"} for i in peak_idx]
    rows += [{"timestamp": series.index[i], "kind": "trough"} for i in trough_idx]
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


@dataclass
class TurningPointResult:
    matched_pairs: pd.DataFrame  # x_time, y_time, offset_minutes, kind
    match_rate: float            # fraction of x turning points with a matching y turning point
    median_offset_min: float
    mean_offset_min: float
    baseline_match_rate: float   # expected match rate under random y turning points (bootstrap)
    baseline_p_value: float


def turning_point_lead_lag(
    x: pd.Series,
    y: pd.Series,
    smooth_window: int,
    prominence_x: float,
    prominence_y: float,
    max_offset_minutes: float,
    freq_minutes: float = 1.0,
    n_boot: int = 500,
    random_state: int = 0,
) -> TurningPointResult:
    """Match each turning point in x to the nearest same-kind turning point in y.

    A match only counts if it falls within +/-max_offset_minutes and (loosely)
    "x leads": we look at the nearest y turning point within the window and
    record its signed offset (y_time - x_time), positive meaning y follows x.
    A bootstrap (random circular shift of y's turning points) gives a null
    match rate to judge whether the observed match rate is more than chance
    clustering would produce.
    """
    x_tp = find_turning_points(x, smooth_window, prominence_x)
    y_tp = find_turning_points(y, smooth_window, prominence_y)
    window = pd.Timedelta(minutes=max_offset_minutes)

    def _match(x_points: pd.DataFrame, y_points: pd.DataFrame) -> pd.DataFrame:
        pairs = []
        for _, xrow in x_points.iterrows():
            same_kind = y_points[y_points["kind"] == xrow["kind"]]
            if same_kind.empty:
                continue
            diffs = (same_kind["timestamp"] - xrow["timestamp"])
            within = diffs[diffs.abs() <= window]
            if within.empty:
                continue
            closest = within.abs().idxmin()
            offset = diffs.loc[closest].total_seconds() / 60.0
            pairs.append({
                "x_time": xrow["timestamp"], "y_time": same_kind.loc[closest, "timestamp"],
                "offset_minutes": offset, "kind": xrow["kind"],
            })
        return pd.DataFrame(pairs)

    matched = _match(x_tp, y_tp)
    match_rate = len(matched) / len(x_tp) if len(x_tp) else float("nan")

    rng = np.random.default_rng(random_state)
    if len(y_tp) and len(x_tp):
        span = (y.index[-1] - y.index[0])
        boot_rates = np.empty(n_boot)
        for i in range(n_boot):
            shift = pd.Timedelta(minutes=rng.uniform(0, span.total_seconds() / 60.0))
            y_shifted = y_tp.copy()
            y_shifted["timestamp"] = y.index[0] + (
                (y_shifted["timestamp"] - y.index[0] + shift) % span
            )
            boot_rates[i] = len(_match(x_tp, y_shifted)) / len(x_tp)
        baseline_rate = float(np.mean(boot_rates))
        baseline_p = float(np.mean(boot_rates >= match_rate)) if not np.isnan(match_rate) else float("nan")
    else:
        baseline_rate, baseline_p = float("nan"), float("nan")

    return TurningPointResult(
        matched_pairs=matched,
        match_rate=match_rate,
        median_offset_min=float(matched["offset_minutes"].median()) if len(matched) else float("nan"),
        mean_offset_min=float(matched["offset_minutes"].mean()) if len(matched) else float("nan"),
        baseline_match_rate=baseline_rate,
        baseline_p_value=baseline_p,
    )


# --------------------------------------------------------------- orchestration

@dataclass
class LeadLagReport:
    geo: str
    cross_corr: CrossCorrResult
    granger: pd.DataFrame
    directional: list[DirectionalResult]
    magnitude: list[MagnitudeResult]
    turning_points: TurningPointResult


def analyze(
    trends_interest: pd.Series,
    price: pd.Series,
    geo: str = "",
    max_lag_minutes: int = 120,
    freq_minutes: float = 1.0,
    directional_lags_minutes: tuple[int, ...] = (0, 5, 15, 30, 60, 120),
    turning_point_smooth_min: int = 5,
    turning_point_max_offset_min: float = 90,
) -> LeadLagReport:
    """Run the full battery of lead-lag tests for one geo's trends vs. one price series."""
    price_returns = log_returns(price)

    cc = cross_correlation(trends_interest, price_returns, max_lag_min=max_lag_minutes, freq_minutes=freq_minutes)

    max_lag_steps = max(1, int(round(max_lag_minutes / freq_minutes)))
    granger_steps = min(max_lag_steps, 30)  # keep the F-test tractable / avoid overfitting at long lags
    granger = granger_causality(trends_interest, price_returns, max_lag_steps=granger_steps)

    directional = [
        directional_accuracy(trends_interest, price, lag_steps=int(round(m / freq_minutes)))
        for m in directional_lags_minutes
    ]
    magnitude = [
        magnitude_regression(trends_interest, price, lag_steps=int(round(m / freq_minutes)))
        for m in directional_lags_minutes
    ]

    interest_std = trends_interest.std()
    price_std = log_returns(price).std() * price.mean()  # rough price-scale prominence
    tp = turning_point_lead_lag(
        trends_interest, price,
        smooth_window=turning_point_smooth_min,
        prominence_x=0.5 * interest_std,
        prominence_y=0.5 * price_std,
        max_offset_minutes=turning_point_max_offset_min,
        freq_minutes=freq_minutes,
    )

    return LeadLagReport(
        geo=geo, cross_corr=cc, granger=granger,
        directional=directional, magnitude=magnitude, turning_points=tp,
    )
