"""Shared constants for the Bitcoin trends/price lead-lag pipeline."""

KEYWORD = "Bitcoin"
CATEGORY_ALL = 0  # "All categories" in Google Trends

# Worldwide ("") plus a handful of markets that historically drive a large
# share of Bitcoin search + trading volume. Kept short on purpose: pytrends
# has no official quota, but Google throttles/blocks an IP that fires many
# requests back to back, so each extra geo directly costs wall-clock time
# (REQUEST_DELAY_SEC per geo, per poll).
GEOS = {
    "": "Worldwide",
    "US": "United States",
    "GB": "United Kingdom",
    "IN": "India",
    "DE": "Germany",
    "JP": "Japan",
    "KR": "South Korea",
    "BR": "Brazil",
    "NG": "Nigeria",
}

# Real-time Trends windows, from finest to coarsest granularity.
# 'now 4-H' -> ~1 minute resolution, last 4 hours
# 'now 1-d' -> ~8 minute resolution, last 24 hours
# 'now 7-d' -> hourly resolution, last 7 days
TIMEFRAME_MINUTE = "now 4-H"
TIMEFRAME_8MIN = "now 1-d"
TIMEFRAME_HOURLY = "now 7-d"

# Seconds to sleep between consecutive pytrends requests (per geo, per retry).
# This is the practical "limit" pytrends users hit: Google returns 429s if you
# hammer the endpoint. 60s is conservative; lower at your own risk.
REQUEST_DELAY_SEC = 60
MAX_RETRIES = 5
BACKOFF_BASE_SEC = 30

# Binance klines (no API key required) used as the price source. BTCUSDT is
# a reasonable proxy for a "global" BTC price; swap SYMBOL for a regional
# pair if you want to test a specific market against its local search interest.
BINANCE_SYMBOL = "BTCUSDT"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_INTERVAL = "1m"
BINANCE_MAX_LIMIT = 1000  # max candles per request

DATA_DIR = "data"
OUTPUT_DIR = "output"
