"""Forecast accuracy metrics: WAPE, MASE and bias, overall and by hierarchy level."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .hierarchy import LEVELS, Hierarchy


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error: ``sum|y - f| / sum y``."""
    total = float(np.abs(actual).sum())
    return float(np.abs(actual - forecast).sum() / total) if total > 0 else float("nan")


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Signed error as a share of demand. Positive means over-forecasting."""
    total = float(np.abs(actual).sum())
    return float((forecast - actual).sum() / total) if total > 0 else float("nan")


def naive_scale(Y_train: np.ndarray, season: int = 7) -> np.ndarray:
    """In-sample seasonal-naive MAE per series, the MASE denominator."""
    return np.abs(Y_train[season:] - Y_train[:-season]).mean(axis=0)


def mase(actual: np.ndarray, forecast: np.ndarray, scale: np.ndarray) -> float:
    """Mean absolute scaled error averaged over series.

    ``actual`` and ``forecast`` are ``(n_obs, n_series)``; series whose in-sample scale is zero
    are skipped because MASE is undefined for them.
    """
    mae = np.abs(actual - forecast).mean(axis=0)
    ok = scale > 0
    return float((mae[ok] / scale[ok]).mean())


def evaluate_levels(
    actual: np.ndarray,
    forecast: np.ndarray,
    hier: Hierarchy,
    scale: np.ndarray,
) -> pd.DataFrame:
    """WAPE, MASE and bias per hierarchy level.

    ``actual`` and ``forecast`` are ``(n_origins, horizon, n_all)``.
    """
    a = actual.reshape(-1, hier.n_all)
    f = forecast.reshape(-1, hier.n_all)
    rows = []
    for li, name in enumerate(LEVELS):
        idx = np.flatnonzero(hier.level == li)
        rows.append(
            {
                "level": name,
                "n_series": len(idx),
                "wape": wape(a[:, idx], f[:, idx]),
                "mase": mase(a[:, idx], f[:, idx], scale[idx]),
                "bias": bias(a[:, idx], f[:, idx]),
            }
        )
    return pd.DataFrame(rows)
