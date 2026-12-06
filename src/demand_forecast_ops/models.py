"""Forecasters: seasonal naive, ETS (statsforecast) and a global LightGBM direct model.

All forecasters take the *aggregated* history ``Y`` of shape ``(n_days, n_all)`` and an
origin index ``t`` (the last observed day). They may only read ``Y[: t + 1]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from .calendar import calendar_features
from .features import (
    YOY_SHIFT,
    centered_mean_7,
    demand_scale,
    history_features,
)
from .hierarchy import Hierarchy

SEASON = 7


def seasonal_naive(Y: np.ndarray, t: int, horizon: int) -> np.ndarray:
    """Repeat the last observed week. Returns ``(horizon, n_series)``."""
    h = np.arange(1, horizon + 1)
    src = t + h - SEASON * np.ceil(h / SEASON).astype(int)
    return Y[src].copy()


def ets_forecast(
    Y: np.ndarray,
    t: int,
    horizon: int,
    dates: pd.DatetimeIndex,
    window: int = 364,
    n_jobs: int = 1,  # more threads oversubscribe shared machines and run far slower,
) -> np.ndarray:
    """AutoETS (weekly season) fitted per series on the last ``window`` days up to ``t``."""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS

    lo = max(0, t + 1 - window)
    hist = Y[lo : t + 1]
    n_days, n_series = hist.shape
    df = pd.DataFrame(
        {
            "unique_id": np.repeat(np.arange(n_series), n_days),
            "ds": np.tile(dates[lo : t + 1].to_numpy(), n_series),
            "y": hist.T.ravel(),
        }
    )
    sf = StatsForecast(models=[AutoETS(season_length=SEASON)], freq="D", n_jobs=n_jobs)
    out = sf.forecast(df=df, h=horizon)
    out = out.sort_values(["unique_id", "ds"])
    fc = out["AutoETS"].to_numpy().reshape(n_series, horizon).T
    return np.maximum(fc, 0.0)


@dataclass
class LGBMConfig:
    n_estimators: int = 150
    learning_rate: float = 0.06
    num_leaves: int = 31
    min_child_samples: int = 100
    subsample: float = 0.7
    colsample_bytree: float = 0.8
    tweedie_variance_power: float = 1.2
    origin_stride: int = 7
    min_origin: int = 90
    n_jobs: int = 1  # more threads oversubscribe shared machines and run far slower
    seed: int = 0


@dataclass
class GlobalLGBM:
    """One direct multi-horizon model for every series in the hierarchy.

    A training row is ``(origin t, series s, horizon h)``. History features come from days
    ``<= t``. Target-day features are things known in advance: calendar, holidays and the
    planned promotion share. The target is ``y[t+h] / scale[t]`` under a Tweedie objective,
    which handles zeros and lets one model serve units from 0.1 to thousands.
    """

    hier: Hierarchy
    dates: pd.DatetimeIndex
    promo_all: np.ndarray  # (n_days, n_all) share of descendants on promotion
    horizon: int
    cfg: LGBMConfig = field(default_factory=LGBMConfig)
    model: lgb.LGBMRegressor | None = None

    def __post_init__(self) -> None:
        future = pd.date_range(self.dates[-1], periods=self.horizon + 1, freq="D")[1:]
        self._cal = calendar_features(self.dates.append(future))
        self._cal_cols = list(self._cal.columns)
        self._cal_arr = self._cal.to_numpy(dtype=np.float64)

    # -- feature construction -------------------------------------------------------------
    def prepare(self, Y: np.ndarray) -> None:
        """Compute the causal history tensors once for the whole panel."""
        self._Y = Y
        self._hist = history_features(Y)
        self._hist_names = list(self._hist)
        self._hist_arr = np.stack([self._hist[k] for k in self._hist_names], axis=0)
        self._scale = demand_scale(self._hist["roll_mean_28"], self._hist["roll_mean_91"])
        self._c7 = centered_mean_7(Y)

    def _rows(self, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Feature matrix, scale and (origin, series, h) index for the given origins."""
        n_all = self.hier.n_all
        h = np.arange(1, self.horizon + 1)
        o = np.repeat(origins, len(h) * n_all)
        hh = np.tile(np.repeat(h, n_all), len(origins))
        s = np.tile(np.arange(n_all), len(origins) * len(h))
        tgt = o + hh
        hist = self._hist_arr[:, o, s].T / 1.0  # (rows, n_hist)
        scale = self._scale[o, s]
        roll91 = self._hist["roll_mean_91"]
        rel = hist / scale[:, None]
        # year-over-year: the same week last year, relative to that period's own level
        src = tgt - YOY_SHIFT
        ok = src >= 91
        yoy = np.full(len(o), np.nan)
        base = roll91[np.where(ok, src - 3, 0), s]
        yoy[ok] = self._c7[src[ok], s[ok]] / np.maximum(base[ok], 0.05)
        cal = self._cal_arr[tgt]
        promo_t = self.promo_all[tgt, s]
        promo_now = self.promo_all[o, s]
        cols = [
            rel,
            np.log1p(scale)[:, None],
            hist[:, [self._hist_names.index("days_since_sale")]],
            cal,
            promo_t[:, None],
            promo_now[:, None],
            yoy[:, None],
            hh[:, None],
            self.hier.level[s][:, None],
            (self.hier.store[s] + 1)[:, None],
            (self.hier.category[s] + 1)[:, None],
        ]
        X = np.hstack(cols).astype(np.float32)
        return X, scale, np.stack([o, s, hh], axis=1)

    @property
    def feature_names(self) -> list[str]:
        return (
            [f"rel_{n}" for n in self._hist_names]
            + ["log_scale", "days_since_sale"]
            + self._cal_cols
            + ["promo_target", "promo_now", "yoy_ratio", "horizon", "level", "store", "category"]
        )

    # -- fit / predict --------------------------------------------------------------------
    def fit(self, cutoff: int) -> None:
        """Train on targets observed up to and including day ``cutoff``."""
        last_origin = cutoff - self.horizon
        origins = np.arange(self.cfg.min_origin, last_origin + 1, self.cfg.origin_stride)
        X, scale, idx = self._rows(origins)
        y = self._Y[idx[:, 0] + idx[:, 2], idx[:, 1]] / scale
        assert idx[:, 0].max() + self.horizon <= cutoff, "training target past the cutoff"
        c = self.cfg
        self.model = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=c.tweedie_variance_power,
            n_estimators=c.n_estimators,
            learning_rate=c.learning_rate,
            num_leaves=c.num_leaves,
            min_child_samples=c.min_child_samples,
            subsample=c.subsample,
            subsample_freq=1,
            colsample_bytree=c.colsample_bytree,
            max_bin=63,
            n_jobs=c.n_jobs,
            random_state=c.seed,
            verbose=-1,
        )
        cat_idx = [self.feature_names.index(n) for n in ("level", "store", "category")]
        self.model.fit(X, y, sample_weight=np.sqrt(scale), categorical_feature=cat_idx)

    def predict(self, t: int) -> np.ndarray:
        """Forecast days ``t+1 .. t+H`` for all series using history up to ``t``."""
        if self.model is None:
            raise RuntimeError("call fit() first")
        X, scale, _ = self._rows(np.array([t]))
        pred = self.model.predict(X) * scale
        n_all = self.hier.n_all
        return np.maximum(pred.reshape(self.horizon, n_all), 0.0)
