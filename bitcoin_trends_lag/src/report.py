"""Turn a LeadLagReport (or several, one per geo) into plots + a markdown summary."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .lead_lag import LeadLagReport


def plot_cross_correlation(report: LeadLagReport, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4))
    table = report.cross_corr.table
    colors = ["#d62728" if p < 0.05 else "#1f77b4" for p in table["p_value_fdr"]]  # per-lag, diagnostic only
    ax.bar(table["lag_min"], table["corr"], color=colors, width=max(table["lag_min"].diff().median(), 1))
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("lag (minutes); positive = trends leads price")
    ax.set_ylabel("cross-correlation")
    ax.set_title(f"{report.geo or 'Worldwide'}: trends vs. price-return cross-correlation")
    fig.tight_layout()
    path = out_dir / f"ccf_{report.geo or 'WORLD'}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_overlay(trends: pd.Series, price: pd.Series, geo: str, out_dir: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(trends.index, trends.values, color="#1f77b4", label="search interest")
    ax1.set_ylabel("search interest (0-100)", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(price.index, price.values, color="#d62728", label="price")
    ax2.set_ylabel("price", color="#d62728")
    ax1.set_title(f"{geo or 'Worldwide'}: search interest vs. price")
    fig.tight_layout()
    path = out_dir / f"overlay_{geo or 'WORLD'}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def summarize_markdown(reports: list[LeadLagReport]) -> str:
    lines = ["# Bitcoin search-interest vs. price: lead-lag summary", ""]
    lines.append("| geo | best CCF lag (min) | CCF | global perm p | directional acc @15m | Granger p (trends->price, lag=5) | turning-point match rate | median TP offset (min) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in reports:
        dir15 = next((d for d in r.directional if d.lag_min == 15), None)
        granger5 = r.granger.loc[r.granger["lag_steps"] == 5, "p_x_causes_y_fdr"]
        granger5 = float(granger5.iloc[0]) if len(granger5) else float("nan")
        lines.append(
            f"| {r.geo or 'Worldwide'} | {r.cross_corr.best_lag_min} | {r.cross_corr.best_corr:.3f} | "
            f"{r.cross_corr.best_p_value:.3f} | {dir15.accuracy if dir15 else float('nan'):.3f} | "
            f"{granger5:.3f} | {r.turning_points.match_rate:.2f} | {r.turning_points.median_offset_min:.1f} |"
        )
    lines.append("")
    lines.append(
        "Read this as a screen, not a verdict: with many lags and several geos tested, "
        "FDR-corrected p-values control for that multiple-comparison problem, but a single "
        "run over a short window is still a small sample for a market this noisy. Re-run "
        "over a longer accumulated history before trusting a specific lag."
    )
    return "\n".join(lines)
