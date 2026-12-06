"""Turn forecasts into inventory decisions and simulate what they would have cost.

Policy: periodic review, order-up-to. Every ``review`` days each store x SKU orders enough to
bring its inventory position (on hand + on order) up to ``S``; an order arrives ``lead`` days
later; unmet demand is lost. ``S`` must cover demand over the protection period
``P = lead + review``. Three ways of setting ``S`` are compared on identical demand:

* ``naive_cover``: trailing 28-day mean demand times ``P`` plus a fixed number of days of
  cover. This is the rule of thumb a lot of replenishment still runs on.
* ``moving_average_z``: the textbook version, trailing mean times ``P`` plus
  ``z * sigma * sqrt(P)`` safety stock from trailing daily volatility.
* ``forecast_conformal``: the reconciled global forecast summed over ``P`` plus a safety stock
  equal to a conformal quantile of the *cumulative* forecast error over ``P`` days, learned
  from earlier origins whose protection period had already played out.

Demand in the simulation is the synthetic generator's unconstrained demand, which in this
repo is exactly what the forecaster saw. Real sales are censored by stockouts, see README.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import Backtest
from .intervals import assign_groups, conformal_quantile


@dataclass(frozen=True)
class InventoryConfig:
    lead: int = 3
    review: int = 7
    holding_rate: float = 0.25  # annual holding cost as a share of unit cost
    tau: float = 0.95  # target cycle service level for the forecast policy
    naive_days: float = 3.0  # fixed safety days for the rule-of-thumb policy
    z: float = 1.645  # textbook policy z for the same nominal service level
    lookback: int = 12
    overstock_days: int = 7

    @property
    def protection(self) -> int:
        return self.lead + self.review


@dataclass
class SimResult:
    sales: np.ndarray  # (days, n_series)
    lost: np.ndarray
    on_hand: np.ndarray  # end-of-day
    demand: np.ndarray


def trailing_stats(Y_bottom: np.ndarray, t: int, window: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Trailing mean and std of daily demand up to and including day ``t``."""
    w = Y_bottom[max(0, t + 1 - window) : t + 1]
    return w.mean(axis=0), w.std(axis=0)


def naive_levels(bt: Backtest, cfg: InventoryConfig, days: float | None = None) -> np.ndarray:
    """Order-up-to levels for the rule-of-thumb policy, ``(n_eval, n_bottom)``."""
    b = bt.hier.bottom_slice
    extra = cfg.naive_days if days is None else days
    out = []
    for i in bt.eval_idx:
        mean, _ = trailing_stats(bt.Y[:, b], int(bt.origins[i]))
        out.append(mean * (cfg.protection + extra))
    return np.stack(out)


def moving_average_levels(bt: Backtest, cfg: InventoryConfig, z: float | None = None) -> np.ndarray:
    """Order-up-to levels for the textbook mean + z * sigma * sqrt(P) policy."""
    b = bt.hier.bottom_slice
    zz = cfg.z if z is None else z
    out = []
    for i in bt.eval_idx:
        mean, std = trailing_stats(bt.Y[:, b], int(bt.origins[i]))
        out.append(mean * cfg.protection + zz * std * np.sqrt(cfg.protection))
    return np.stack(out)


def cumulative_error_scores(
    bt: Backtest, forecast: np.ndarray, protection: int
) -> tuple[np.ndarray, np.ndarray]:
    """Signed cumulative-window errors, scaled by demand level, for every origin.

    Returns ``scores (n_origins, n_bottom)`` and velocity-tercile ``groups`` of the same shape.
    A positive score means demand over the protection period exceeded the forecast.
    """
    b = bt.hier.bottom_slice
    actual_sum = bt.actual[:, :protection, b].sum(axis=1)
    fc_sum = forecast[:, :protection, b].sum(axis=1)
    scale = bt.level_mean[:, b]
    scores = (actual_sum - fc_sum) / (scale * protection)
    groups = np.stack([assign_groups(bt.hier, bt.level_mean[i])[b] for i in range(len(bt.origins))])
    return scores, groups


def forecast_levels(
    bt: Backtest, forecast: np.ndarray, cfg: InventoryConfig, tau: float | None = None
) -> np.ndarray:
    """Order-up-to levels from forecasts plus a conformal safety stock, ``(n_eval, n_bottom)``."""
    p = cfg.protection
    tt = cfg.tau if tau is None else tau
    b = bt.hier.bottom_slice
    scores, groups = cumulative_error_scores(bt, forecast, p)
    horizon = forecast.shape[1]
    out = []
    for i in bt.eval_idx:
        # only origins whose full horizon had been observed by day t_i may calibrate
        matured = np.flatnonzero(bt.origins + horizon <= bt.origins[i])[-cfg.lookback :]
        fc_sum = forecast[i][:p][:, b].sum(axis=0)
        q = np.zeros(len(fc_sum))
        for g in np.unique(groups[i]):
            pool = scores[matured][groups[matured] == g]
            qg = conformal_quantile(pool, 1 - tt)
            q[groups[i] == g] = max(qg, 0.0)
        out.append(fc_sum + q * bt.level_mean[i, b] * p)
    return np.stack(out)


def simulate(
    demand: np.ndarray,
    levels: np.ndarray,
    init: np.ndarray,
    cfg: InventoryConfig,
) -> SimResult:
    """Simulate periodic-review order-up-to inventory.

    ``demand`` is ``(n_reviews * review, n_series)`` and ``levels`` is ``(n_reviews, n_series)``.
    Orders are placed at the start of each review day after that day's arrivals.
    """
    n_days, n_series = demand.shape
    n_rev = levels.shape[0]
    assert n_days == n_rev * cfg.review
    arrivals = np.zeros((n_days + cfg.lead + 1, n_series))
    on_hand = init.copy()
    sales = np.zeros_like(demand)
    lost = np.zeros_like(demand)
    end_oh = np.zeros_like(demand)
    for d in range(n_days):
        on_hand = on_hand + arrivals[d]
        if d % cfg.review == 0:
            position = on_hand + arrivals[d + 1 :].sum(axis=0)
            order = np.maximum(levels[d // cfg.review] - position, 0.0)
            arrivals[d + cfg.lead] += order
        sold = np.minimum(on_hand, demand[d])
        sales[d] = sold
        lost[d] = demand[d] - sold
        on_hand = on_hand - sold
        end_oh[d] = on_hand
    return SimResult(sales=sales, lost=lost, on_hand=end_oh, demand=demand)


def summarize(
    sim: SimResult,
    unit_cost: np.ndarray,
    price: np.ndarray,
    future_demand: np.ndarray,
    cfg: InventoryConfig,
) -> dict[str, float]:
    """Service, stockout, overstock and cost metrics for one simulated policy.

    ``future_demand[d]`` is the demand over the ``overstock_days`` after day ``d``; end-of-day
    stock above it is overstock (it would not sell within the window).
    """
    total_demand = float(sim.demand.sum())
    n_days = sim.demand.shape[0]
    cycles = sim.lost.reshape(n_days // cfg.review, cfg.review, -1).sum(axis=1)
    overstock = np.maximum(sim.on_hand - future_demand, 0.0)
    holding = float((sim.on_hand * unit_cost * cfg.holding_rate / 365.0).sum())
    lost_margin = float((sim.lost * (price - unit_cost)).sum())
    return {
        "fill_rate": float(sim.sales.sum() / total_demand),
        "stockout_day_rate": float((sim.lost > 0).mean()),
        "cycle_service_level": float((cycles == 0).mean()),
        "lost_units": float(sim.lost.sum()),
        "avg_on_hand_units": float(sim.on_hand.mean(axis=0).sum()),
        "overstock_share": float(overstock.sum() / max(sim.on_hand.sum(), 1e-9)),
        "avg_overstock_units": float(overstock.mean(axis=0).sum()),
        "holding_cost": holding,
        "lost_margin": lost_margin,
        "total_cost": holding + lost_margin,
    }


def future_demand_window(
    demand_full: np.ndarray, start: int, n_days: int, window: int
) -> np.ndarray:
    """Demand over the ``window`` days after each simulated day (end-of-day perspective)."""
    csum = np.vstack([np.zeros((1, demand_full.shape[1])), np.cumsum(demand_full, axis=0)])
    d = start + np.arange(n_days)
    return csum[d + 1 + window] - csum[d + 1]


def run_inventory_study(
    bt: Backtest,
    forecast: np.ndarray,
    bottom: pd.DataFrame,
    cfg: InventoryConfig | None = None,
    alt_forecasts: dict[str, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Compare policies at their default settings and sweep each one's safety parameter.

    ``alt_forecasts`` adds rows that reuse the conformal safety-stock rule with other forecasts
    (for example seasonal naive and ETS) so forecast quality is isolated from the policy rule.

    Returns ``(policy_table, frontier, matched)`` where ``matched`` holds the headline
    reductions at equal fill rate.
    """
    cfg = cfg or InventoryConfig()
    b = bt.hier.bottom_slice
    n_rev = len(bt.eval_idx)
    day0 = int(bt.origins[bt.first_eval]) + 1
    n_days = n_rev * cfg.review
    demand = bt.Y[day0 : day0 + n_days, b]
    future = future_demand_window(bt.Y[:, b], day0, n_days, cfg.overstock_days)
    unit_cost = bottom["unit_cost"].to_numpy()
    price = bottom["price"].to_numpy()
    mean0, _ = trailing_stats(bt.Y[:, b], day0 - 1)
    init = mean0 * cfg.protection  # identical starting stock for every policy

    def run(levels: np.ndarray) -> dict[str, float]:
        sim = simulate(demand, levels, init, cfg)
        return summarize(sim, unit_cost, price, future, cfg)

    defaults = {
        f"naive_cover (+{cfg.naive_days:g} days)": naive_levels(bt, cfg),
        f"moving_average_z (z={cfg.z})": moving_average_levels(bt, cfg),
        f"forecast_conformal (tau={cfg.tau})": forecast_levels(bt, forecast, cfg),
    }
    # Same conformal safety-stock rule, weaker forecasts: isolates what forecast accuracy buys.
    for name, alt in (alt_forecasts or {}).items():
        defaults[f"{name}_conformal (tau={cfg.tau})"] = forecast_levels(bt, alt, cfg)
    table = pd.DataFrame({name: run(lv) for name, lv in defaults.items()}).T
    table.index.name = "policy"

    sweeps: list[dict[str, float | str]] = []
    for k in np.arange(0.0, 24.01, 0.5):
        sweeps.append({"policy": "naive_cover", "param": float(k), **run(naive_levels(bt, cfg, k))})
    for z in np.arange(0.0, 5.01, 0.25):
        sweeps.append(
            {
                "policy": "moving_average_z",
                "param": float(z),
                **run(moving_average_levels(bt, cfg, z)),
            }
        )
    for tau in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99):
        sweeps.append(
            {
                "policy": "forecast_conformal",
                "param": tau,
                **run(forecast_levels(bt, forecast, cfg, tau)),
            }
        )
    frontier = pd.DataFrame(sweeps)
    return table, frontier, matched_comparison(table, frontier, cfg)


def _interp(x: float, xs: np.ndarray, ys: np.ndarray) -> float:
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    if x < xs[0] or x > xs[-1]:
        return float("nan")
    return float(np.interp(x, xs, ys))


def matched_comparison(
    table: pd.DataFrame, frontier: pd.DataFrame, cfg: InventoryConfig
) -> dict[str, float]:
    """Headline numbers: what the baselines need to match the forecast policy's service level.

    The forecast policy's fill rate and inventory come from its default row. For each baseline
    the sweep is interpolated at that fill rate to find the inventory it would have carried,
    and at that inventory to find the fill rate and lost units it would have delivered.
    """
    fc = table.loc[f"forecast_conformal (tau={cfg.tau})"]
    out: dict[str, float] = {
        "forecast_fill_rate": float(fc["fill_rate"]),
        "forecast_avg_on_hand_units": float(fc["avg_on_hand_units"]),
    }
    for name in ("naive_cover", "moving_average_z"):
        sw = frontier[frontier["policy"] == name]
        inv_at_fill = _interp(
            float(fc["fill_rate"]), sw["fill_rate"].to_numpy(), sw["avg_on_hand_units"].to_numpy()
        )
        fill_at_inv = _interp(
            float(fc["avg_on_hand_units"]),
            sw["avg_on_hand_units"].to_numpy(),
            sw["fill_rate"].to_numpy(),
        )
        lost_at_inv = _interp(
            float(fc["avg_on_hand_units"]),
            sw["avg_on_hand_units"].to_numpy(),
            sw["lost_units"].to_numpy(),
        )
        out[f"{name}_inventory_at_same_fill"] = inv_at_fill
        out[f"{name}_inventory_reduction_at_same_fill"] = (
            1 - float(fc["avg_on_hand_units"]) / inv_at_fill
            if inv_at_fill == inv_at_fill
            else float("nan")
        )
        out[f"{name}_fill_rate_at_same_inventory"] = fill_at_inv
        out[f"{name}_lost_units_at_same_inventory"] = lost_at_inv
        out[f"{name}_lost_unit_reduction_at_same_inventory"] = (
            1 - float(fc["lost_units"]) / lost_at_inv
            if lost_at_inv == lost_at_inv
            else float("nan")
        )
    return out
