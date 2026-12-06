from __future__ import annotations

import numpy as np
import pytest

from demand_forecast_ops.hierarchy import LEVELS
from demand_forecast_ops.reconcile import (
    is_coherent,
    projection_matrix,
    reconcile,
    shrink_covariance,
)


def test_hierarchy_structure(small_data, small_hier):
    h = small_hier
    n_b = small_data.sales.shape[1]
    assert h.S.shape == (1 + 3 + 4 + 12 + n_b, n_b)
    assert h.n_bottom == n_b
    assert np.array_equal(h.S[h.bottom_slice], np.eye(n_b))
    for level in LEVELS[:-1]:
        idx = h.level_index(level)
        # every bottom series belongs to exactly one series at each level
        assert np.array_equal(h.S[idx].sum(axis=0), np.ones(n_b))


def test_aggregation_matches_manual_sums(small_data, small_hier):
    Y = small_hier.aggregate(small_data.sales)
    assert np.allclose(Y[:, 0], small_data.sales.sum(axis=1))
    s1 = small_hier.names.index("store=S01")
    mask = (small_data.bottom["store"] == "S01").to_numpy()
    assert np.allclose(Y[:, s1], small_data.sales[:, mask].sum(axis=1))


def _noisy_base(rng, S, n_rows=5, noise=1.0):
    truth = rng.uniform(5, 20, size=(n_rows, S.shape[1])) @ S.T
    return truth, truth + rng.normal(0, noise, truth.shape)


def test_reconciled_forecasts_are_coherent(small_hier):
    rng = np.random.default_rng(0)
    _, base = _noisy_base(rng, small_hier.S)
    assert not is_coherent(base, small_hier.S)
    resid = rng.normal(size=(200, small_hier.n_all))
    W = shrink_covariance(resid)
    for method in ("bottom_up", "ols", "mint_shrink"):
        assert is_coherent(reconcile(base, small_hier.S, method, W=W), small_hier.S)


def test_bottom_up_keeps_bottom_forecasts(small_hier):
    rng = np.random.default_rng(1)
    _, base = _noisy_base(rng, small_hier.S)
    out = reconcile(base, small_hier.S, "bottom_up")
    assert np.allclose(out[:, small_hier.bottom_slice], base[:, small_hier.bottom_slice])


def test_coherent_input_is_a_fixed_point(small_hier):
    rng = np.random.default_rng(2)
    truth, _ = _noisy_base(rng, small_hier.S)
    W = shrink_covariance(rng.normal(size=(200, small_hier.n_all)))
    for method in ("ols", "mint_shrink"):
        assert np.allclose(reconcile(truth, small_hier.S, method, W=W), truth)


def test_unbiasedness_condition_holds(small_hier):
    """G S = I is what makes reconciliation preserve unbiased base forecasts."""
    S = small_hier.S
    rng = np.random.default_rng(3)
    W = shrink_covariance(rng.normal(size=(300, small_hier.n_all)))
    for method in ("bottom_up", "ols", "mint_shrink"):
        g = projection_matrix(S, method, W)
        assert np.allclose(g @ S, np.eye(S.shape[1]), atol=1e-8)


def test_mint_with_identity_covariance_equals_ols(small_hier):
    S = small_hier.S
    g_ols = projection_matrix(S, "ols")
    g_mint = projection_matrix(S, "mint_shrink", np.eye(S.shape[0]))
    assert np.allclose(g_ols, g_mint)


def test_mint_beats_base_when_noise_is_heteroscedastic(small_hier):
    """With the true error covariance, MinT must lower squared error versus base forecasts."""
    S = small_hier.S
    rng = np.random.default_rng(4)
    scales = 0.5 + 3 * rng.random(S.shape[0])
    W = np.diag(scales**2)
    truth = rng.uniform(5, 20, size=(400, S.shape[1])) @ S.T
    base = truth + rng.normal(size=truth.shape) * scales
    g = projection_matrix(S, "mint_shrink", W)
    rec = (base @ g.T) @ S.T
    assert ((rec - truth) ** 2).mean() < ((base - truth) ** 2).mean()


def test_non_negative_clip_keeps_coherence(small_hier):
    rng = np.random.default_rng(5)
    base = rng.normal(0, 1, size=(3, small_hier.n_all))
    out = reconcile(base, small_hier.S, "ols")
    assert (out >= -1e-12).all()
    assert is_coherent(out, small_hier.S)


def test_shrink_covariance_properties():
    rng = np.random.default_rng(6)
    resid = rng.normal(size=(120, 10)) * np.arange(1, 11)
    W = shrink_covariance(resid)
    assert np.allclose(W, W.T)
    assert np.linalg.eigvalsh(W).min() > 0
    assert np.allclose(np.diag(W), resid.var(axis=0, ddof=1), rtol=1e-6)


def test_unknown_method_rejected(small_hier):
    with pytest.raises(ValueError):
        projection_matrix(small_hier.S, "nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        projection_matrix(small_hier.S, "mint_shrink")
