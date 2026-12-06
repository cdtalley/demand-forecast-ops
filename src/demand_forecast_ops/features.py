"""Causal history features for the global model.

Every array here is indexed ``[day, series]`` and the value at day ``t`` is computed from
``y[: t + 1]`` only. That is the leakage contract for the whole repo and it is unit-tested by
corrupting the future and checking that nothing at or before the origin moves.
"""

from __future__ import annotations

import numpy as np

LAGS = (0, 1, 2, 6, 7, 13, 14, 20, 21, 27, 28)
ROLL_WINDOWS = (7, 28, 91)
YOY_SHIFT = 364


def _rolling_mean(y: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over ``window`` days (shorter at the start, never looks forward)."""
    csum = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y, axis=0)])
    idx = np.arange(1, y.shape[0] + 1)
    lo = np.maximum(idx - window, 0)
    return (csum[idx] - csum[lo]) / (idx - lo)[:, None]


def centered_mean_7(y: np.ndarray) -> np.ndarray:
    """Mean over ``d-3 .. d+3``. Only safe to read at days ``d <= t - 3``."""
    csum = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y, axis=0)])
    n = y.shape[0]
    d = np.arange(n)
    lo = np.maximum(d - 3, 0)
    hi = np.minimum(d + 4, n)
    return (csum[hi] - csum[lo]) / (hi - lo)[:, None]


def history_features(y: np.ndarray) -> dict[str, np.ndarray]:
    """Causal per-day, per-series history features from ``y`` of shape ``(n_days, n_series)``."""
    n_days, n_series = y.shape
    feats: dict[str, np.ndarray] = {}
    for lag in LAGS:
        shifted = np.full_like(y, np.nan)
        shifted[lag:] = y[: n_days - lag] if lag else y
        feats[f"lag_{lag}"] = shifted
    for w in ROLL_WINDOWS:
        feats[f"roll_mean_{w}"] = _rolling_mean(y, w)
    sq = _rolling_mean(y**2, 28)
    feats["roll_std_28"] = np.sqrt(np.maximum(sq - feats["roll_mean_28"] ** 2, 0.0))
    feats["zero_frac_28"] = _rolling_mean((y == 0).astype(np.float64), 28)
    since = np.zeros_like(y)
    run = np.zeros(n_series)
    for t in range(n_days):
        run = np.where(y[t] > 0, 0.0, run + 1.0)
        since[t] = run
    feats["days_since_sale"] = np.minimum(since, 60.0)
    return feats


def demand_scale(roll28: np.ndarray, roll91: np.ndarray) -> np.ndarray:
    """Level used to normalise each series so one model can serve units from 0.1 to 1,000s."""
    return np.maximum(0.5 * roll28 + 0.5 * roll91, 0.05)
