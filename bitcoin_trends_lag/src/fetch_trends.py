"""Google Trends downloader for Bitcoin search interest, via pytrends.

Google Trends does not expose a historical minute-level API. The only way to
get minute/hourly resolution is the "real-time" windows (`now 4-H`, `now 1-d`,
`now 7-d`), each of which is re-normalised to 0-100 *within that window* on
every call. To build a continuous series you must poll repeatedly and stitch
windows together using their overlap, rescaling each new window so its
overlap segment matches the already-stored series (the standard trick used to
extend Google Trends' relative-only output into a comparable long series).

This module fetches one window at a time and appends/rescales into a local
CSV per geo, so running it on a schedule (e.g. every 30-60 min via cron)
gradually builds up a continuous multi-hour/day history you can analyse.
"""
from __future__ import annotations

import logging
import random
import time
from pathlib import Path

import pandas as pd
from pytrends.request import TrendReq

from . import config

log = logging.getLogger(__name__)


def _build_pytrends() -> TrendReq:
    return TrendReq(hl="en-US", tz=0)


def fetch_window(
    pytrends: TrendReq,
    geo: str,
    timeframe: str = config.TIMEFRAME_MINUTE,
    keyword: str = config.KEYWORD,
    cat: int = config.CATEGORY_ALL,
) -> pd.DataFrame:
    """Fetch one real-time interest-over-time window for a single geo.

    Retries with exponential backoff + jitter on 429s, since that is the
    dominant failure mode ("pytrends' limit") rather than a documented quota.
    """
    last_err = None
    for attempt in range(config.MAX_RETRIES):
        try:
            pytrends.build_payload([keyword], cat=cat, timeframe=timeframe, geo=geo)
            df = pytrends.interest_over_time()
            if df.empty:
                raise ValueError(f"empty response for geo={geo!r} timeframe={timeframe!r}")
            df = df.rename(columns={keyword: "interest"})[["interest"]]
            df.index.name = "timestamp"
            return df
        except Exception as exc:  # pytrends raises plain Exception/ResponseError on 429
            last_err = exc
            sleep_for = config.BACKOFF_BASE_SEC * (2 ** attempt) + random.uniform(0, 5)
            log.warning(
                "trends fetch failed (geo=%s, attempt %d/%d): %s -- backing off %.0fs",
                geo, attempt + 1, config.MAX_RETRIES, exc, sleep_for,
            )
            time.sleep(sleep_for)
    raise RuntimeError(f"giving up fetching geo={geo!r} after {config.MAX_RETRIES} retries") from last_err


def _rescale_and_merge(history: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Merge a freshly-fetched window into stored history.

    Both series are on Google's 0-100 relative scale, computed independently
    per request, so they aren't directly comparable. We rescale `new` by the
    ratio of means over the timestamps the two windows share (their overlap),
    then take new values going forward and keep old history untouched.
    """
    if history.empty:
        return new.sort_index()

    overlap_idx = history.index.intersection(new.index)
    if len(overlap_idx) >= 3:
        hist_mean = history.loc[overlap_idx, "interest"].mean()
        new_mean = new.loc[overlap_idx, "interest"].mean()
        if new_mean > 0:
            scale = hist_mean / new_mean
            new = new.copy()
            new["interest"] = new["interest"] * scale
    else:
        log.warning("no meaningful overlap between stored history and new window; appending unscaled")

    combined = pd.concat([history, new])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


def poll_and_store(geo: str, data_dir: str = config.DATA_DIR, timeframe: str = config.TIMEFRAME_MINUTE) -> Path:
    """Fetch the latest window for `geo` and merge it into data/trends_<geo>.csv."""
    pytrends = _build_pytrends()
    new_df = fetch_window(pytrends, geo=geo, timeframe=timeframe)

    out_path = Path(data_dir) / f"trends_{geo or 'WORLD'}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        history = pd.read_csv(out_path, index_col="timestamp", parse_dates=True)
    else:
        history = pd.DataFrame(columns=["interest"])
        history.index.name = "timestamp"

    merged = _rescale_and_merge(history, new_df)
    merged.to_csv(out_path)
    log.info("wrote %d rows to %s", len(merged), out_path)
    return out_path


def poll_all_geos(geos: dict[str, str] | None = None, data_dir: str = config.DATA_DIR, timeframe: str = config.TIMEFRAME_MINUTE) -> None:
    """Poll every configured geo, sleeping between calls to respect Google's rate limits."""
    geos = geos or config.GEOS
    for i, geo in enumerate(geos):
        poll_and_store(geo, data_dir=data_dir, timeframe=timeframe)
        if i < len(geos) - 1:
            time.sleep(config.REQUEST_DELAY_SEC)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    poll_all_geos()
