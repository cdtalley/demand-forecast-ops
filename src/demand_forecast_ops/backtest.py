"""Rolling-origin backtest with weekly origins and no future leakage.

At each origin ``t`` every method sees only ``Y[: t + 1]``, forecasts ``H`` days ahead, and is
scored against what actually happened. Origins before ``first_eval`` are *calibration*
origins: they feed conformal intervals, safety-stock quantiles and model selection but are
never reported as results.

Two things are checked rather than assumed. The global model asserts that no training target
lies past its cutoff, and the test suite re-runs forecasts after corrupting the future.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import demand_scale
from .hierarchy import Hierarchy, build_hierarchy
from .models import GlobalLGBM, LGBMConfig, ets_forecast, seasonal_naive
from .reconcile import apply_projection, projection_matrix, shrink_covariance
from .synthetic import SalesData

BASE_METHODS = ("snaive", "ets", "lgbm")
RECON_METHODS = ("base", "bottom_up", "ols", "mint_shrink")
MINT_WINDOW = 364


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int = 14
    step: int = 7
    n_eval: int = 26
    n_calib: int = 8
    lgbm_refit_every: int = 4  # refit the global model every k origins (monthly)
    ets_window: int = 364
    n_jobs: int = 2
    lgbm: LGBMConfig = field(default_factory=LGBMConfig)
    use_ets: bool = True


@dataclass
class Backtest:
    hier: Hierarchy
    config: BacktestConfig
    dates: pd.DatetimeIndex
    Y: np.ndarray  # (n_days, n_all)
    origins: np.ndarray  # (n_origins,) last observed day of each origin
    first_eval: int  # position in `origins` of the first evaluation origin
    forecasts: dict[tuple[str, str], np.ndarray]  # (n_origins, H, n_all)
    actual: np.ndarray  # (n_origins, H, n_all)
    level_mean: np.ndarray  # (n_origins, n_all) demand level known at each origin
    mase_scale: np.ndarray  # (n_all,) in-sample seasonal-naive MAE before the first eval origin

    @property
    def eval_idx(self) -> np.ndarray:
        return np.arange(self.first_eval, len(self.origins))

    @property
    def calib_idx(self) -> np.ndarray:
        return np.arange(0, self.first_eval)


def make_origins(n_days: int, cfg: BacktestConfig) -> np.ndarray:
    """Weekly origins ending so the last horizon fits inside the data."""
    last = n_days - 1 - cfg.horizon
    n = cfg.n_eval + cfg.n_calib
    return last - cfg.step * np.arange(n)[::-1]


def promo_share(promo: np.ndarray, hier: Hierarchy) -> np.ndarray:
    """Share of descendants on promotion for every series, ``(n_days, n_all)``."""
    return (promo @ hier.S.T) / hier.S.sum(axis=1)


def mint_covariance(Y: np.ndarray, t: int) -> np.ndarray:
    """Shrunk covariance of one-step seasonal-naive residuals over the 364 days up to ``t``."""
    lo = max(t + 1 - MINT_WINDOW, 7)
    resid = Y[lo : t + 1] - Y[lo - 7 : t + 1 - 7]
    return shrink_covariance(resid)


def run_backtest(
    data: SalesData, cfg: BacktestConfig | None = None, verbose: bool = True
) -> Backtest:
    cfg = cfg or BacktestConfig()
    hier = build_hierarchy(data.bottom)
    Y = hier.aggregate(data.sales)
    n_days = Y.shape[0]
    origins = make_origins(n_days, cfg)
    if origins[0] < 400:
        raise ValueError("not enough history: first origin needs >= 400 days before it")
    H = cfg.horizon
    promo_all = promo_share(data.promo.astype(np.float64), hier)

    lgbm = GlobalLGBM(hier, data.dates, promo_all, H, cfg.lgbm)
    lgbm.prepare(Y)
    roll28 = lgbm._hist["roll_mean_28"]
    roll91 = lgbm._hist["roll_mean_91"]

    base: dict[str, list[np.ndarray]] = {m: [] for m in BASE_METHODS}
    mint_w: list[np.ndarray] = []
    start = time.time()
    for k, t in enumerate(origins):
        t = int(t)
        base["snaive"].append(seasonal_naive(Y, t, H))
        if cfg.use_ets:
            base["ets"].append(
                ets_forecast(Y, t, H, data.dates, window=cfg.ets_window, n_jobs=cfg.n_jobs)
            )
        if k % cfg.lgbm_refit_every == 0:
            lgbm.fit(cutoff=t)
        base["lgbm"].append(lgbm.predict(t))
        mint_w.append(mint_covariance(Y, t))
        if verbose:
            print(f"origin {k + 1}/{len(origins)} (day {t}) {time.time() - start:.0f}s", flush=True)

    proj = {
        r: [projection_matrix(hier.S, r, w) for w in mint_w]  # type: ignore[arg-type]
        for r in RECON_METHODS
        if r != "base"
    }
    forecasts: dict[tuple[str, str], np.ndarray] = {}
    for m, arrs in base.items():
        if not arrs:
            continue
        stacked = np.stack(arrs)
        for r in RECON_METHODS:
            if r == "base":
                forecasts[(m, r)] = stacked
                continue
            forecasts[(m, r)] = np.stack(
                [apply_projection(stacked[i], hier.S, proj[r][i]) for i in range(len(origins))]
            )

    actual = np.stack([Y[t + 1 : t + 1 + H] for t in origins])
    level_mean = demand_scale(roll28[origins], roll91[origins])
    first_eval = cfg.n_calib
    t0 = int(origins[first_eval])
    mase_scale = np.abs(Y[7 : t0 + 1] - Y[: t0 + 1 - 7]).mean(axis=0)
    return Backtest(
        hier=hier,
        config=cfg,
        dates=data.dates,
        Y=Y,
        origins=origins,
        first_eval=first_eval,
        forecasts=forecasts,
        actual=actual,
        level_mean=level_mean,
        mase_scale=mase_scale,
    )
