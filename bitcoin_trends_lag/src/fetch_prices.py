"""BTC price downloader (1-minute candles) via the public Binance klines API.

No API key required. Binance caps each response at 1000 candles, so
`fetch_range` pages backwards/forwards in 1000-minute chunks to cover longer
spans. Falls back is intentionally not implemented here: if Binance is
unreachable from your network, swap BINANCE_KLINES_URL/BINANCE_SYMBOL for
another OHLCV source (CoinGecko's /market_chart/range gives 5-minute
granularity for ranges under ~1 day, hourly beyond that) and keep the same
`interest`-style ["timestamp", "price"] output shape so downstream code
doesn't change.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_asset_volume", "num_trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def fetch_klines(
    start_ms: int,
    end_ms: int,
    symbol: str = config.BINANCE_SYMBOL,
    interval: str = config.BINANCE_INTERVAL,
) -> pd.DataFrame:
    """Fetch 1-minute OHLCV candles between start_ms and end_ms (epoch millis)."""
    rows = []
    cursor = start_ms
    session = requests.Session()
    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": config.BINANCE_MAX_LIMIT,
        }
        resp = session.get(config.BINANCE_KLINES_URL, params=params, timeout=15)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        last_open_time = batch[-1][0]
        if last_open_time <= cursor:
            break
        cursor = last_open_time + 1
        if len(batch) < config.BINANCE_MAX_LIMIT:
            break
        time.sleep(0.2)  # be polite; Binance's public limit is generous but not infinite

    if not rows:
        return pd.DataFrame(columns=["timestamp", "price"]).set_index("timestamp")

    df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["price"] = df["close"].astype(float)
    return df.set_index("timestamp")[["price"]]


def fetch_last_n_hours(hours: float, symbol: str = config.BINANCE_SYMBOL) -> pd.DataFrame:
    end = pd.Timestamp.utcnow()
    start = end - pd.Timedelta(hours=hours)
    return fetch_klines(int(start.timestamp() * 1000), int(end.timestamp() * 1000), symbol=symbol)


def poll_and_store(hours: float = 4, data_dir: str = config.DATA_DIR, symbol: str = config.BINANCE_SYMBOL) -> Path:
    """Fetch the last `hours` of 1-minute candles and merge into data/prices_<symbol>.csv."""
    new_df = fetch_last_n_hours(hours, symbol=symbol)

    out_path = Path(data_dir) / f"prices_{symbol}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        history = pd.read_csv(out_path, index_col="timestamp", parse_dates=True)
    else:
        history = pd.DataFrame(columns=["price"])
        history.index.name = "timestamp"

    combined = pd.concat([history, new_df])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined.to_csv(out_path)
    log.info("wrote %d rows to %s", len(combined), out_path)
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    poll_and_store()
