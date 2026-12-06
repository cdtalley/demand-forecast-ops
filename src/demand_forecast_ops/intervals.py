"""Split-conformal prediction intervals from rolling-origin forecast errors.

For an origin ``t`` the calibration set is the scaled absolute errors of forecasts issued at
earlier origins whose *entire* horizon has already been observed (``t_j + H <= t``). Nothing
from the future of ``t`` ever reaches the interval, and the guarantee needs no distributional
assumption: under exchangeability of recent errors, the interval covers at the nominal rate.

Errors are scaled by each series' demand level so fast and slow movers can share a pool, and
pools are split by hierarchy level and, for bottom series, by sales-velocity tercile, because
a 30-unit-a-day SKU and a 0.3-unit-a-day SKU do not have the same error distribution.
"""

from __future__ import annotations

import numpy as np

from .hierarchy import Hierarchy


def assign_groups(hier: Hierarchy, level_mean: np.ndarray) -> np.ndarray:
    """Pool id per series. Aggregates use their level; bottom series use a velocity tercile.

    ``level_mean`` is each series' trailing demand level at the origin, ``(n_all,)``.
    """
    groups = hier.level.astype(int).copy()
    b = hier.bottom_slice
    cuts = np.quantile(level_mean[b], [1 / 3, 2 / 3])
    groups[b] = hier.level[b] + np.digitize(level_mean[b], cuts)
    return groups


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected ``1 - alpha`` quantile of calibration scores."""
    n = scores.size
    if n == 0:
        return float("nan")
    rank = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.partition(scores, rank - 1)[rank - 1])


def conformal_intervals(
    forecast: np.ndarray,
    actual: np.ndarray,
    origins: np.ndarray,
    scale: np.ndarray,
    groups: np.ndarray,
    target_idx: np.ndarray,
    alpha: float,
    lookback: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower and upper bounds for the origins in ``target_idx``.

    Args:
        forecast, actual: ``(n_origins, horizon, n_series)`` for every origin incl. calibration.
        origins: ``(n_origins,)`` day index of each origin (last observed day).
        scale: ``(n_origins, n_series)`` demand level known at each origin.
        groups: ``(n_origins, n_series)`` pool id known at each origin.
        target_idx: positions in ``origins`` to produce intervals for.
        alpha: miscoverage, e.g. 0.1 for 90% intervals.
        lookback: most recent matured origins used for calibration.
    """
    horizon, n_s = forecast.shape[1:]
    scores = np.abs(actual - forecast) / scale[:, None, :]
    lower = np.full((len(target_idx), horizon, n_s), np.nan)
    upper = np.full_like(lower, np.nan)
    for k, i in enumerate(target_idx):
        matured = np.flatnonzero(origins + horizon <= origins[i])[-lookback:]
        if matured.size == 0:
            continue
        for g in np.unique(groups[i]):
            target_series = np.flatnonzero(groups[i] == g)
            for h in range(horizon):
                pool = scores[matured, h, :][groups[matured] == g]
                q = conformal_quantile(pool, alpha)
                w = q * scale[i, target_series]
                f = forecast[i, h, target_series]
                lower[k, h, target_series] = np.maximum(f - w, 0.0)
                upper[k, h, target_series] = f + w
    return lower, upper


def coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Share of observations inside ``[lower, upper]``."""
    ok = ~np.isnan(lower)
    return float(((actual >= lower) & (actual <= upper))[ok].mean())
