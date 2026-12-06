from __future__ import annotations

import json

import numpy as np
import pytest

from demand_forecast_ops import quick_config, run_experiment
from demand_forecast_ops.cli import main
from demand_forecast_ops.reconcile import is_coherent


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("quick")
    return out, run_experiment(quick_config(), out_dir=out, verbose=False)


def test_artifacts_written(quick_run):
    out, _ = quick_run
    for name in (
        "results.json",
        "report.md",
        "accuracy.png",
        "inventory_frontier.png",
        "forecast_total.png",
        "drift_monitor.png",
    ):
        assert (out / name).stat().st_size > 0, name
    assert json.loads((out / "results.json").read_text())["synthetic"] is True


def test_global_model_beats_seasonal_naive(quick_run):
    _, res = quick_run
    acc = {(r["method"], r["recon"]): r for r in res["accuracy"]}
    assert acc[("lgbm", "base")]["bottom_wape"] < acc[("snaive", "base")]["bottom_wape"]
    assert acc[("lgbm", "base")]["bottom_mase"] < acc[("snaive", "base")]["bottom_mase"]


def test_intervals_are_close_to_nominal(quick_run):
    _, res = quick_run
    assert 0.80 < res["intervals"]["90"]["overall_coverage"] < 0.97
    assert 0.65 < res["intervals"]["80"]["overall_coverage"] < 0.92


def test_inventory_results_are_sane(quick_run):
    _, res = quick_run
    pol = {p["policy"].split(" ")[0]: p for p in res["inventory"]["policies"]}
    assert 0.5 < pol["naive_cover"]["fill_rate"] <= 1.0
    fc = pol["forecast_conformal"]
    assert fc["fill_rate"] > pol["moving_average_z"]["fill_rate"]
    assert fc["avg_on_hand_units"] < pol["naive_cover"]["avg_on_hand_units"] * 1.25


def test_drift_monitor_finds_the_injected_shift(quick_run):
    _, res = quick_run
    d = res["drift"]
    assert d["detected"] is True
    assert d["detection_lag_days"] is not None and d["detection_lag_days"] < 30


def test_reconciled_backtest_forecasts_are_coherent():
    from demand_forecast_ops import run_backtest
    from demand_forecast_ops.synthetic import generate

    cfg = quick_config()
    bt = run_backtest(generate(cfg.generator), cfg.backtest, verbose=False)
    for (_, recon), fc in bt.forecasts.items():
        if recon != "base":
            assert all(is_coherent(fc[i], bt.hier.S) for i in range(len(bt.origins)))
    assert np.isfinite(bt.mase_scale).all()


def test_cli_generate_and_demo(tmp_path):
    csv = tmp_path / "sales.csv"
    assert (
        main(["generate", "--out", str(csv), "--stores", "2", "--skus", "4", "--days", "60"]) == 0
    )
    assert len(csv.read_text().splitlines()) == 2 * 4 * 60 + 1
    assert main(["demo", "--quick", "--out", str(tmp_path / "demo")]) == 0
    assert (tmp_path / "demo" / "results.json").exists()
