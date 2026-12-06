"""Drift monitoring on forecast error.

A forecast is only worth acting on while its errors look like they did when it was trusted.
Each store x category stream of daily scaled forecast error is monitored with a two-sided
CUSUM. The reference mean and spread come from the calibration weeks, before the evaluation
period starts, and a stream alarms when its cumulative standardised bias crosses ``h``.

Scaled error: ``(actual - forecast) / level`` where ``level`` is the series' trailing demand
level known when the forecast was issued, so streams of different size are comparable. Only
errors for days that have already happened feed the monitor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import Backtest


@dataclass(frozen=True)
class DriftConfig:
    k: float = 0.5  # CUSUM allowance, in reference standard deviations
    h: float = 8.0  # alarm threshold, in reference standard deviations
    days_per_origin: int = 7  # only the first week of each forecast is used


def error_streams(bt: Backtest, forecast: np.ndarray, series_idx: np.ndarray, days: int = 7):
    """Daily scaled error for the given series, in time order across all origins.

    Returns ``errors (n_days, n_series)`` and ``day_index (n_days,)`` (position in the panel).
    Origins are weekly, so with ``days=7`` consecutive origins tile time with no overlap.
    """
    err = (bt.actual[:, :days, :] - forecast[:, :days, :])[:, :, series_idx]
    err = err / bt.level_mean[:, None, series_idx]
    day_idx = bt.origins[:, None] + 1 + np.arange(days)[None, :]
    return err.reshape(-1, len(series_idx)), day_idx.ravel()


def cusum(z: np.ndarray, k: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided CUSUM with reset after an alarm.

    Returns the running statistic ``(n, 2)`` (upper, lower) and the alarm flags ``(n,)``.
    """
    stat = np.zeros((len(z), 2))
    alarms = np.zeros(len(z), dtype=bool)
    up = lo = 0.0
    for i, v in enumerate(z):
        up = max(0.0, up + v - k)
        lo = max(0.0, lo - v - k)
        # Record the crossing value, then reset so the next step starts clean.
        if up > h or lo > h:
            alarms[i] = True
            stat[i] = (up, lo)
            up = lo = 0.0
        else:
            stat[i] = (up, lo)
    return stat, alarms


def monitor(
    bt: Backtest,
    forecast: np.ndarray,
    cfg: DriftConfig | None = None,
    drifted: tuple[int, int] | None = None,
    drift_start_day: int | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run the monitor over every store x category stream.

    ``drifted`` (store id, category id) and ``drift_start_day`` are only used to *score* the
    monitor against the injected ground truth. The detector never sees them.
    """
    cfg = cfg or DriftConfig()
    hier = bt.hier
    idx = hier.level_index("store_category")
    errors, day_idx = error_streams(bt, forecast, idx, cfg.days_per_origin)
    n_ref = len(bt.calib_idx) * cfg.days_per_origin
    ref = errors[:n_ref]
    mu = ref.mean(axis=0)
    sd = np.maximum(ref.std(axis=0, ddof=1), 1e-6)
    z = (errors - mu) / sd

    rows = []
    stats: dict[int, np.ndarray] = {}
    for j, s in enumerate(idx):
        stat, alarms = cusum(z[n_ref:, j], cfg.k, cfg.h)
        stats[int(s)] = stat
        alarm_days = day_idx[n_ref:][alarms]
        rows.append(
            {
                "series": hier.names[s],
                "store_id": int(hier.store[s]),
                "category_id": int(hier.category[s]),
                "n_alarms": int(alarms.sum()),
                "first_alarm_day": int(alarm_days[0]) if alarm_days.size else -1,
            }
        )
    table = pd.DataFrame(rows)
    summary: dict[str, object] = {
        "k": cfg.k,
        "h": cfg.h,
        "n_streams": len(idx),
        "monitored_days": int(errors.shape[0] - n_ref),
        "reference_days": n_ref,
    }
    if drifted is not None and drift_start_day is not None:
        is_drift = (table["store_id"] == drifted[0]) & (table["category_id"] == drifted[1])
        hit = table[is_drift].iloc[0]
        others = table[~is_drift]
        summary.update(
            {
                "drifted_series": str(hit["series"]),
                "detected": bool(hit["first_alarm_day"] >= drift_start_day),
                "detection_lag_days": (
                    int(hit["first_alarm_day"] - drift_start_day)
                    if hit["first_alarm_day"] >= drift_start_day
                    else None
                ),
                "alarms_before_drift_on_drifted_series": int(
                    hit["n_alarms"]
                    if hit["first_alarm_day"] < drift_start_day and hit["first_alarm_day"] >= 0
                    else 0
                ),
                "false_alarm_streams": int((others["n_alarms"] > 0).sum()),
                "false_alarms_total": int(others["n_alarms"].sum()),
                "healthy_streams": len(others),
            }
        )
    summary["_stats"] = stats  # for plotting; stripped before serialising
    summary["_day_idx"] = day_idx[n_ref:]
    return table, summary
