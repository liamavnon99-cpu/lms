"""End-to-end CLI: poll trends + prices, align, run lead-lag analysis, write a report.

Usage
-----
One-off poll (run this repeatedly, e.g. every 30-60 min via cron, to build up
enough history for the analysis step to be meaningful):

    python -m src.pipeline poll

Run the analysis over whatever has been accumulated in data/:

    python -m src.pipeline analyze

Both steps require outbound network access to Google Trends and Binance,
which this development sandbox's egress policy blocks (see README.md).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import align, config, fetch_prices, fetch_trends, report
from .lead_lag import analyze as run_lead_lag

log = logging.getLogger(__name__)


def cmd_poll(args: argparse.Namespace) -> None:
    fetch_trends.poll_all_geos(data_dir=args.data_dir, timeframe=args.timeframe)
    fetch_prices.poll_and_store(hours=args.price_hours, data_dir=args.data_dir)


def cmd_analyze(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    price_path = data_dir / f"prices_{config.BINANCE_SYMBOL}.csv"
    if not price_path.exists():
        raise SystemExit(f"no price data at {price_path}; run `poll` first")
    prices = pd.read_csv(price_path, index_col="timestamp", parse_dates=True)["price"]

    reports = []
    for geo in config.GEOS:
        trends_path = data_dir / f"trends_{geo or 'WORLD'}.csv"
        if not trends_path.exists():
            log.warning("no trends data for geo=%r at %s, skipping", geo, trends_path)
            continue
        trends = pd.read_csv(trends_path, index_col="timestamp", parse_dates=True)["interest"]

        merged = align.align_series(trends.to_frame("interest"), prices.to_frame("price"))
        if len(merged) < 30:
            log.warning("only %d aligned points for geo=%r, skipping (need >=30)", len(merged), geo)
            continue

        r = run_lead_lag(merged["interest"], merged["price"], geo=geo, max_lag_minutes=args.max_lag_minutes)
        reports.append(r)

        report.plot_cross_correlation(r, out_dir)
        report.plot_overlay(merged["interest"], merged["price"], geo, out_dir)

    if not reports:
        raise SystemExit("no geo had enough aligned data to analyze")

    md = report.summarize_markdown(reports)
    (out_dir / "summary.md").write_text(md)
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    parser.add_argument("--output-dir", default=config.OUTPUT_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_poll = sub.add_parser("poll", help="fetch the latest trends + price windows and append to data/")
    p_poll.add_argument("--timeframe", default=config.TIMEFRAME_MINUTE)
    p_poll.add_argument("--price-hours", type=float, default=4)
    p_poll.set_defaults(func=cmd_poll)

    p_analyze = sub.add_parser("analyze", help="run the lead-lag analysis over accumulated data/")
    p_analyze.add_argument("--max-lag-minutes", type=int, default=120)
    p_analyze.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    args.func(args)


if __name__ == "__main__":
    main()
