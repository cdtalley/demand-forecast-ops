"""Matplotlib charts for the README. Pure functions: data in, PNG out.

Charts use a dark theme that matches the live demo page (scripts/site_lib.py).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Match --card / --fg / --muted / --accent from scripts/site_lib.py
BG = "#0a0f1a"
FG = "#e9eef8"
MUTED = "#98a3ba"
GRID = "#1a2236"
ACCENT = "#6d9bff"

PALETTE = {"snaive": "#98a3ba", "ets": "#d9a24b", "lgbm": ACCENT}
POLICY_COLORS = {
    "naive_cover": "#98a3ba",
    "moving_average_z": "#d9a24b",
    "forecast_conformal": ACCENT,
    "snaive_conformal": "#b9a0d8",
    "ets_conformal": "#e5b97a",
}


def _style(ax: plt.Axes) -> None:
    fig = ax.figure
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=MUTED)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(alpha=0.35, color=GRID)
    legend = ax.get_legend()
    if legend is not None:
        legend.get_frame().set_facecolor(BG)
        legend.get_frame().set_edgecolor(GRID)
        for text in legend.get_texts():
            text.set_color(FG)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def plot_accuracy(table: pd.DataFrame, path: Path) -> None:
    """Bottom-level WAPE for every base model and reconciliation."""
    recons = list(table["recon"].unique())
    methods = list(table["method"].unique())
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, m in enumerate(methods):
        vals = [
            float(table[(table["method"] == m) & (table["recon"] == r)]["bottom_wape"].iloc[0])
            for r in recons
        ]
        ax.bar(np.arange(len(recons)) + i * width, vals, width, label=m, color=PALETTE.get(m))
    ax.set_xticks(np.arange(len(recons)) + width * (len(methods) - 1) / 2, recons)
    ax.set_ylabel("WAPE at store x SKU level (lower is better)")
    ax.set_title("Backtest accuracy by model and reconciliation (synthetic data)")
    ax.legend(frameon=False, labelcolor=FG)
    _style(ax)
    _save(fig, path)


def plot_forecast(
    dates: pd.DatetimeIndex,
    days: np.ndarray,
    actual: np.ndarray,
    forecast: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    title: str,
    path: Path,
) -> None:
    """Actual vs rolling forecast with its conformal band for one series."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = dates[days]
    ax.fill_between(x, lower, upper, color=ACCENT, alpha=0.22, label="90% conformal interval")
    ax.plot(x, forecast, color=ACCENT, lw=1.6, label="forecast (issued 1-7 days ahead)")
    ax.plot(x, actual, color=FG, lw=1.0, label="actual")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8, labelcolor=FG)
    _style(ax)
    fig.autofmt_xdate()
    _save(fig, path)


def plot_frontier(frontier: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    """Fill rate against average inventory: higher and further left is better."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for name, grp in frontier.groupby("policy"):
        grp = grp.sort_values("avg_on_hand_units")
        ax.plot(
            grp["avg_on_hand_units"],
            100 * grp["fill_rate"],
            "-o",
            ms=3,
            lw=1.4,
            color=POLICY_COLORS[str(name)],
            label=str(name),
        )
    for label, row in table.iterrows():
        key = str(label).split(" ")[0]
        ax.scatter(
            row["avg_on_hand_units"],
            100 * row["fill_rate"],
            s=90,
            facecolors="none",
            edgecolors=POLICY_COLORS[key],
            linewidths=2,
        )
    ax.set_xlabel("average units on hand (all store x SKU)")
    ax.set_ylabel("fill rate (%)")
    ax.set_title("Service vs inventory: every policy swept across its safety setting")
    ax.set_ylim(top=100)
    ax.legend(frameon=False, loc="lower right", labelcolor=FG)
    _style(ax)
    _save(fig, path)


def plot_drift(
    day_idx: np.ndarray,
    dates: pd.DatetimeIndex,
    drifted_stat: np.ndarray,
    healthy_stats: list[np.ndarray],
    h: float,
    drift_day: int | None,
    title: str,
    path: Path,
) -> None:
    """CUSUM statistic for the drifted stream against healthy ones."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = dates[day_idx]
    for s in healthy_stats:
        ax.plot(x, np.maximum(s[:, 0], s[:, 1]), color="#3a455c", lw=0.8)
    ax.plot(
        x,
        np.maximum(drifted_stat[:, 0], drifted_stat[:, 1]),
        color="#e0707a",
        lw=1.8,
        label="drifted stream",
    )
    ax.axhline(h, color=MUTED, ls="--", lw=1, label=f"alarm threshold h={h:g}")
    if drift_day is not None:
        ax.axvline(dates[drift_day], color="#e0707a", ls=":", label="injected shift")
    ax.set_title(title)
    ax.set_ylabel("CUSUM (std. units)")
    ax.legend(frameon=False, loc="upper left", fontsize=8, labelcolor=FG)
    _style(ax)
    fig.autofmt_xdate()
    _save(fig, path)
