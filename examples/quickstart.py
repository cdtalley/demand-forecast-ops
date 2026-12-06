"""Minimal end-to-end use of the library: forecast, plan inventory, check the policy.

Run from the repo root:  python examples/quickstart.py
"""

from __future__ import annotations

from demand_forecast_ops import (
    BacktestConfig,
    GeneratorConfig,
    InventoryConfig,
    generate,
    run_backtest,
)
from demand_forecast_ops.experiment import select_forecast
from demand_forecast_ops.inventory import run_inventory_study
from demand_forecast_ops.models import LGBMConfig


def main() -> None:
    data = generate(GeneratorConfig(n_stores=3, n_skus=8, n_days=600, seed=1))
    cfg = BacktestConfig(
        n_eval=4, n_calib=4, use_ets=False, lgbm=LGBMConfig(n_estimators=60, origin_stride=14)
    )
    bt = run_backtest(data, cfg, verbose=False)
    model, recon = select_forecast(bt)
    print(f"selected on calibration origins: {model} + {recon}")

    table, _, matched = run_inventory_study(
        bt, bt.forecasts[(model, recon)], data.bottom, InventoryConfig()
    )
    print(table[["fill_rate", "avg_on_hand_units", "overstock_share", "total_cost"]].round(3))
    key = "naive_cover_inventory_reduction_at_same_fill"
    print(f"inventory reduction vs rule-of-thumb at equal fill rate: {matched[key]:.1%}")


if __name__ == "__main__":
    main()
