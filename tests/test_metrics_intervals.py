from __future__ import annotations

import numpy as np

from demand_forecast_ops.intervals import conformal_intervals, conformal_quantile, coverage
from demand_forecast_ops.metrics import bias, mase, naive_scale, wape


def test_wape_and_bias_known_values():
    y = np.array([10.0, 20.0, 30.0])
    f = np.array([12.0, 18.0, 30.0])
    assert wape(y, f) == 4 / 60
    assert bias(y, f) == 0.0
    assert bias(y, f + 1) == 3 / 60


def test_mase_is_one_for_the_naive_forecast_in_sample():
    rng = np.random.default_rng(0)
    y = rng.poisson(5, size=(200, 3)).astype(float)
    scale = naive_scale(y)
    actual = y[7:]
    naive = y[:-7]
    assert abs(mase(actual, naive, scale) - 1.0) < 1e-9
    assert mase(actual, actual, scale) == 0.0


def test_conformal_quantile_matches_definition():
    scores = np.arange(1.0, 100.0)  # 99 values
    # ceil((99 + 1) * 0.9) = 90th smallest
    assert conformal_quantile(scores, 0.1) == 90.0
    assert np.isnan(conformal_quantile(np.array([]), 0.1))


def _simulate(rng, n_origins=40, horizon=14, n_series=30):
    scale = np.full((n_origins, n_series), 10.0)
    forecast = rng.uniform(5, 15, size=(n_origins, horizon, n_series))
    actual = forecast + rng.laplace(0, 3, size=forecast.shape)
    origins = 7 * np.arange(n_origins) + 100
    groups = np.zeros((n_origins, n_series), dtype=int)
    return forecast, actual, origins, scale, groups


def test_coverage_is_near_nominal_on_exchangeable_errors():
    rng = np.random.default_rng(0)
    forecast, actual, origins, scale, groups = _simulate(rng)
    target = np.arange(20, 40)
    lo, up = conformal_intervals(forecast, actual, origins, scale, groups, target, alpha=0.1)
    # lower bound is clipped at zero, so score coverage against the unclipped actuals >= 0
    cov = coverage(np.maximum(actual[target], 0), lo, up)
    assert 0.86 < cov < 0.94


def test_intervals_never_use_unmatured_origins():
    rng = np.random.default_rng(1)
    forecast, actual, origins, scale, groups = _simulate(rng)
    target = np.array([25])
    lo1, up1 = conformal_intervals(forecast, actual, origins, scale, groups, target, alpha=0.1)
    # corrupt the actuals of every origin whose horizon had not finished by origin 25
    bad = actual.copy()
    unmatured = origins + 14 > origins[25]
    bad[unmatured] += 1000
    lo2, up2 = conformal_intervals(forecast, bad, origins, scale, groups, target, alpha=0.1)
    assert np.allclose(lo1, lo2) and np.allclose(up1, up2)
