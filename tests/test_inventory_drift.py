from __future__ import annotations

import numpy as np
import pandas as pd

from demand_forecast_ops.drift import cusum
from demand_forecast_ops.inventory import (
    InventoryConfig,
    future_demand_window,
    matched_comparison,
    simulate,
    summarize,
)

CFG = InventoryConfig()


def _demand(n_rev=6, n_series=4, level=2.0):
    return np.full((n_rev * CFG.review, n_series), level)


def test_zero_levels_lose_everything_after_initial_stock():
    demand = _demand()
    sim = simulate(demand, np.zeros((6, 4)), np.zeros(4), CFG)
    assert sim.sales.sum() == 0
    assert sim.lost.sum() == demand.sum()


def test_generous_levels_give_full_service():
    demand = _demand()
    sim = simulate(demand, np.full((6, 4), 40.0), np.full(4, 40.0), CFG)
    assert sim.lost.sum() == 0


def test_conservation_and_nonnegative_stock():
    rng = np.random.default_rng(0)
    demand = rng.poisson(3, size=(6 * CFG.review, 5)).astype(float)
    levels = rng.uniform(10, 50, size=(6, 5))
    sim = simulate(demand, levels, np.full(5, 20.0), CFG)
    assert np.allclose(sim.sales + sim.lost, demand)
    assert (sim.on_hand >= -1e-9).all()


def test_more_safety_stock_never_lowers_fill_rate():
    rng = np.random.default_rng(1)
    demand = rng.poisson(4, size=(10 * CFG.review, 6)).astype(float)
    init = np.full(6, 40.0)
    fills = []
    for level in (20.0, 40.0, 60.0, 90.0):
        sim = simulate(demand, np.full((10, 6), level), init, CFG)
        fills.append(sim.sales.sum() / demand.sum())
    assert fills == sorted(fills)


def test_order_up_to_level_arrives_after_lead_time():
    # one series, demand 1/day, level 10, start empty: first order lands on day `lead`
    demand = np.ones((CFG.review * 2, 1))
    sim = simulate(demand, np.full((2, 1), 10.0), np.zeros(1), CFG)
    assert sim.sales[: CFG.lead].sum() == 0
    assert sim.sales[CFG.lead] == 1


def test_summarize_reports_consistent_numbers():
    demand = _demand()
    sim = simulate(demand, np.full((6, 4), 30.0), np.full(4, 30.0), CFG)
    future = future_demand_window(np.vstack([demand, demand[:8]]), 0, demand.shape[0], 7)
    out = summarize(sim, np.ones(4), np.full(4, 2.0), future, CFG)
    assert out["fill_rate"] == 1.0
    assert out["cycle_service_level"] == 1.0
    assert out["total_cost"] == out["holding_cost"] + out["lost_margin"]
    assert 0 <= out["overstock_share"] <= 1


def test_matched_comparison_interpolates_baseline_inventory():
    table = pd.DataFrame(
        {"fill_rate": [0.97], "avg_on_hand_units": [100.0], "lost_units": [30.0]},
        index=[f"forecast_conformal (tau={CFG.tau})"],
    )
    frontier = pd.DataFrame(
        {
            "policy": ["naive_cover"] * 3 + ["moving_average_z"] * 3,
            "fill_rate": [0.90, 0.97, 0.99] * 2,
            "avg_on_hand_units": [100.0, 150.0, 200.0, 90.0, 125.0, 160.0],
            "lost_units": [100.0, 30.0, 10.0, 90.0, 30.0, 12.0],
        }
    )
    out = matched_comparison(table, frontier, CFG)
    assert abs(out["naive_cover_inventory_at_same_fill"] - 150.0) < 1e-9
    assert abs(out["naive_cover_inventory_reduction_at_same_fill"] - (1 - 100 / 150)) < 1e-9
    assert abs(out["moving_average_z_inventory_at_same_fill"] - 125.0) < 1e-9


def test_cusum_detects_a_shift_and_stays_quiet_otherwise():
    rng = np.random.default_rng(0)
    quiet = rng.normal(size=400)
    _, alarms = cusum(quiet, k=0.5, h=8.0)
    assert not alarms.any()
    shifted = np.concatenate([rng.normal(size=100), rng.normal(loc=1.5, size=100)])
    _, alarms = cusum(shifted, k=0.5, h=8.0)
    first = int(np.flatnonzero(alarms)[0])
    assert 100 <= first < 130


def test_cusum_detects_downward_shift():
    rng = np.random.default_rng(1)
    shifted = np.concatenate([rng.normal(size=80), rng.normal(loc=-1.5, size=80)])
    _, alarms = cusum(shifted, k=0.5, h=8.0)
    assert alarms.any()
