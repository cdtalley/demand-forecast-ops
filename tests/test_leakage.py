"""The no-future-leakage contract, tested by corrupting the future and re-running."""

from __future__ import annotations

import numpy as np

from demand_forecast_ops import BacktestConfig, run_backtest
from demand_forecast_ops.backtest import promo_share
from demand_forecast_ops.features import history_features
from demand_forecast_ops.models import GlobalLGBM, LGBMConfig, seasonal_naive
from demand_forecast_ops.synthetic import GeneratorConfig, SalesData, generate


def test_history_features_are_causal():
    rng = np.random.default_rng(0)
    y = rng.poisson(4, size=(300, 5)).astype(float)
    t = 200
    base = history_features(y)
    y2 = y.copy()
    y2[t + 1 :] = rng.poisson(50, size=y2[t + 1 :].shape)
    other = history_features(y2)
    for name in base:
        assert np.array_equal(base[name][: t + 1], other[name][: t + 1], equal_nan=True), name


def test_seasonal_naive_ignores_the_future():
    rng = np.random.default_rng(1)
    y = rng.poisson(4, size=(100, 3)).astype(float)
    t = 60
    f1 = seasonal_naive(y, t, 14)
    y2 = y.copy()
    y2[t + 1 :] = 999
    assert np.array_equal(f1, seasonal_naive(y2, t, 14))


def _fit_predict(data, hier, Y, cutoff, origin):
    promo = promo_share(data.promo.astype(float), hier)
    m = GlobalLGBM(hier, data.dates, promo, 14, LGBMConfig(n_estimators=30, origin_stride=14))
    m.prepare(Y)
    m.fit(cutoff)
    return m.predict(origin)


def test_global_model_trained_at_a_cutoff_ignores_later_data(small_data, small_hier):
    Y = small_hier.aggregate(small_data.sales)
    cutoff = 450
    clean = _fit_predict(small_data, small_hier, Y, cutoff, cutoff)
    Y2 = Y.copy()
    Y2[cutoff + 1 :] = np.random.default_rng(0).poisson(500, size=Y2[cutoff + 1 :].shape)
    corrupted = _fit_predict(small_data, small_hier, Y2, cutoff, cutoff)
    assert np.allclose(clean, corrupted)


def test_backtest_forecasts_do_not_depend_on_days_after_the_origin():
    cfg = GeneratorConfig(n_stores=2, n_skus=4, n_days=520, seed=3)
    data = generate(cfg)
    bcfg = BacktestConfig(
        n_eval=3, n_calib=2, use_ets=False, lgbm_refit_every=2, lgbm=LGBMConfig(n_estimators=30)
    )
    bt = run_backtest(data, bcfg, verbose=False)
    k = 2  # keep origins 0..k, corrupt everything after origin k
    cut = int(bt.origins[k])
    sales = data.sales.copy()
    sales[cut + 1 :] = np.random.default_rng(1).poisson(300, size=sales[cut + 1 :].shape)
    corrupted = SalesData(sales, data.promo, data.dates, data.bottom, data.config)
    bt2 = run_backtest(corrupted, bcfg, verbose=False)
    for key, fc in bt.forecasts.items():
        assert np.allclose(fc[: k + 1], bt2.forecasts[key][: k + 1]), key
    assert np.array_equal(bt.origins, bt2.origins)
