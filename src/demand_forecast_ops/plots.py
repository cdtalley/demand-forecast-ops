"""Matplotlib charts for the README. Pure functions: data in, PNG out."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {"snaive": "#9aa5b1", "ets": "#d98c3f", "lgbm": "#2f6fdb"}
POLICY_COLORS = {
    "naive_cover": "#9aa5b1",
    "moving_average_z": "#d98c3f",
    "forecast_conformal": "#2f6fdb",
    "snaive_conformal": "#b9a0d8",
    "ets_conformal": "#e5b97a",
}


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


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
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    ax.fill_between(x, lower, upper, color="#2f6fdb", alpha=0.18, label="90% conformal interval")
    ax.plot(x, forecast, color="#2f6fdb", lw=1.6, label="forecast (issued 1-7 days ahead)")
    ax.plot(x, actual, color="#222", lw=1.0, label="actual")
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
        ax.plot(x, np.maximum(s[:, 0], s[:, 1]), color="#c5ccd3", lw=0.8)
    ax.plot(x, np.maximum(drifted_stat[:, 0], drifted_stat[:, 1]), color="#d93f3f", lw=1.8,
            label="drifted stream")  # fmt: skip
    ax.axhline(h, color="#222", ls="--", lw=1, label=f"alarm threshold h={h:g}")
    if drift_day is not None:
        ax.axvline(dates[drift_day], color="#d93f3f", ls=":", label="injected shift")
    ax.set_title(title)
    ax.set_ylabel("CUSUM (std. units)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
