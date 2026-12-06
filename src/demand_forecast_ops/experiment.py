"""End-to-end experiment: generate, backtest, reconcile, interval, plan inventory, monitor.

``run_experiment`` writes ``results.json``, ``report.md`` and the charts to an output folder.
Every number in the README comes from here, produced by ``demand-forecast-ops demo``.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import plots
from .backtest import RECON_METHODS, Backtest, BacktestConfig, run_backtest
from .drift import DriftConfig, monitor
from .hierarchy import LEVELS
from .intervals import assign_groups, conformal_intervals, coverage
from .inventory import InventoryConfig, run_inventory_study
from .metrics import evaluate_levels
from .models import LGBMConfig
from .synthetic import CATEGORIES, DriftSpec, GeneratorConfig, SalesData, generate

INTERVAL_LEVELS = (0.8, 0.9)


@dataclass(frozen=True)
class ExperimentConfig:
    generator: GeneratorConfig = field(
        default_factory=lambda: GeneratorConfig(drift=DriftSpec(2, "Beverages", 970, 1.35))
    )
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    inventory: InventoryConfig = field(default_factory=InventoryConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)


def quick_config() -> ExperimentConfig:
    """A small configuration that runs in about a minute, used by the tests and CI smoke run."""
    return ExperimentConfig(
        generator=GeneratorConfig(
            n_stores=4, n_skus=12, n_days=700, drift=DriftSpec(1, "Beverages", 650, 1.4)
        ),
        backtest=BacktestConfig(
            n_eval=6,
            n_calib=6,
            lgbm_refit_every=3,
            use_ets=False,
            lgbm=LGBMConfig(n_estimators=60, origin_stride=14),
        ),
    )


def _cache_key(cfg: ExperimentConfig) -> str:
    return hashlib.sha256(
        json.dumps(asdict(cfg), default=str, sort_keys=True).encode()
    ).hexdigest()[:16]


def accuracy_table(bt: Backtest) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """One row per (base model, reconciliation) with bottom-level and all-level metrics."""
    rows = []
    detail: dict[str, pd.DataFrame] = {}
    ev = bt.eval_idx
    for (method, recon), fc in bt.forecasts.items():
        lv = evaluate_levels(bt.actual[ev], fc[ev], bt.hier, bt.mase_scale)
        detail[f"{method}/{recon}"] = lv
        bottom = lv[lv["level"] == "bottom"].iloc[0]
        rows.append(
            {
                "method": method,
                "recon": recon,
                "bottom_wape": bottom["wape"],
                "bottom_mase": bottom["mase"],
                "bottom_bias": bottom["bias"],
                "mean_level_wape": float(lv["wape"].mean()),
                **{f"wape_{r.level}": r.wape for r in lv.itertuples()},
            }
        )
    return pd.DataFrame(rows), detail


def select_forecast(bt: Backtest) -> tuple[str, str]:
    """Pick the best (model, reconciliation) by bottom-level WAPE on the *calibration* origins.

    Selection never touches an evaluation origin, so the reported results are not tuned on
    the data they are reported on.
    """
    b = bt.hier.bottom_slice
    ci = bt.calib_idx
    best, best_score = None, np.inf
    for key, fc in bt.forecasts.items():
        a = bt.actual[ci][:, :, b]
        score = float(np.abs(a - fc[ci][:, :, b]).sum() / a.sum())
        if score < best_score:
            best, best_score = key, score
    assert best is not None
    return best


def interval_study(
    bt: Backtest, forecast: np.ndarray
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Conformal coverage and width by hierarchy level for the chosen forecast."""
    groups = np.stack([assign_groups(bt.hier, bt.level_mean[i]) for i in range(len(bt.origins))])
    ev = bt.eval_idx
    out: dict[str, Any] = {}
    bands: dict[str, np.ndarray] = {}
    for level in INTERVAL_LEVELS:
        lo, up = conformal_intervals(
            forecast, bt.actual, bt.origins, bt.level_mean, groups, ev, alpha=1 - level
        )
        bands[f"lower_{level}"], bands[f"upper_{level}"] = lo, up
        act = bt.actual[ev]
        per_level = {}
        for li, name in enumerate(LEVELS):
            idx = np.flatnonzero(bt.hier.level == li)
            width = (up - lo)[:, :, idx].sum() / max(act[:, :, idx].sum(), 1e-9)
            per_level[name] = {
                "coverage": coverage(act[:, :, idx], lo[:, :, idx], up[:, :, idx]),
                "width_vs_demand": float(width),
            }
        out[f"{int(level * 100)}"] = {
            "overall_coverage": coverage(act, lo, up),
            "by_level": per_level,
        }
    return out, bands


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


def run_experiment(
    cfg: ExperimentConfig | None = None,
    out_dir: str | Path = "docs",
    cache_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    cfg = cfg or ExperimentConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data: SalesData = generate(cfg.generator)

    bt: Backtest | None = None
    cache_file = Path(cache_dir) / f"backtest-{_cache_key(cfg)}.pkl" if cache_dir else None
    if cache_file and cache_file.exists():
        bt = pickle.loads(cache_file.read_bytes())
    if bt is None:
        bt = run_backtest(data, cfg.backtest, verbose=verbose)
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(pickle.dumps(bt))

    acc, detail = accuracy_table(bt)
    chosen = select_forecast(bt)
    forecast = bt.forecasts[chosen]
    intervals, bands = interval_study(bt, forecast)
    alt = {
        m: bt.forecasts[(m, chosen[1])]
        for m in ("snaive", "ets")
        if (m, chosen[1]) in bt.forecasts and m != chosen[0]
    }
    table, frontier, matched = run_inventory_study(bt, forecast, data.bottom, cfg.inventory, alt)

    drifted = cfg.generator.drift
    cats = sorted(CATEGORIES)
    drift_table, drift_summary = monitor(
        bt,
        forecast,
        cfg.drift,
        drifted=(drifted.store_index, cats.index(drifted.category)) if drifted else None,
        drift_start_day=drifted.start_day if drifted else None,
    )

    # charts
    plots.plot_accuracy(acc, out / "accuracy.png")
    plots.plot_frontier(frontier, table, out / "inventory_frontier.png")
    _forecast_chart(bt, forecast, bands, data, out / "forecast_total.png")
    _drift_chart(bt, drift_table, drift_summary, drifted, cfg, out / "drift_monitor.png")

    results = _jsonable(
        {
            "synthetic": True,
            "config": asdict(cfg),
            "n_series": {"all": bt.hier.n_all, "bottom": bt.hier.n_bottom},
            "origins": {
                "n_eval": len(bt.eval_idx),
                "n_calibration": len(bt.calib_idx),
                "first_eval_day": int(bt.origins[bt.first_eval]),
                "horizon": cfg.backtest.horizon,
            },
            "selected_forecast": {"model": chosen[0], "reconciliation": chosen[1]},
            "accuracy": acc.to_dict(orient="records"),
            "accuracy_by_level": {k: v.to_dict(orient="records") for k, v in detail.items()},
            "intervals": intervals,
            "inventory": {
                "policies": table.reset_index().to_dict(orient="records"),
                "matched": matched,
                "frontier": frontier.to_dict(orient="records"),
            },
            "drift": {**drift_summary, "streams": drift_table.to_dict(orient="records")},
        }
    )
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (out / "report.md").write_text(render_report(results))
    return results


def _forecast_chart(
    bt: Backtest, forecast: np.ndarray, bands: dict[str, np.ndarray], data: SalesData, path: Path
) -> None:
    """Total-demand series: first week of every evaluation forecast, stitched in time."""
    ev = bt.eval_idx
    s = 0  # total
    days = (bt.origins[ev][:, None] + 1 + np.arange(7)[None, :]).ravel()
    plots.plot_forecast(
        data.dates,
        days,
        bt.actual[ev][:, :7, s].ravel(),
        forecast[ev][:, :7, s].ravel(),
        bands["lower_0.9"][:, :7, s].ravel(),
        bands["upper_0.9"][:, :7, s].ravel(),
        "Total units per day, rolling weekly forecasts (synthetic data)",
        path,
    )


def _drift_chart(
    bt: Backtest,
    table: pd.DataFrame,
    summary: dict[str, Any],
    drifted: DriftSpec | None,
    cfg: ExperimentConfig,
    path: Path,
) -> None:
    stats = summary["_stats"]
    idx = bt.hier.level_index("store_category")
    drift_series = None
    if drifted:
        cat_id = sorted(CATEGORIES).index(drifted.category)
        drift_series = next(
            int(s)
            for s in idx
            if bt.hier.store[s] == drifted.store_index and bt.hier.category[s] == cat_id
        )
    healthy = [stats[int(s)] for s in idx if int(s) != drift_series]
    plots.plot_drift(
        summary["_day_idx"],
        bt.dates,
        stats[drift_series] if drift_series is not None else healthy[0],
        healthy,
        cfg.drift.h,
        drifted.start_day if drifted else None,
        "CUSUM of scaled forecast error by store x category",
        path,
    )


def render_report(res: dict[str, Any]) -> str:
    """A short markdown report of one run."""
    acc = pd.DataFrame(res["accuracy"])
    lines = ["# Experiment report (synthetic data)", ""]
    sel = res["selected_forecast"]
    lines += [
        "Selected forecast (chosen on calibration origins): "
        f"**{sel['model']} + {sel['reconciliation']}**",
        "",
    ]
    lines += [
        "## Accuracy at store x SKU level",
        "",
        "| model | reconciliation | WAPE | MASE | bias |",
        "|---|---|---:|---:|---:|",
    ]
    for r in acc.itertuples():
        lines.append(
            f"| {r.method} | {r.recon} | {r.bottom_wape:.3f} | {r.bottom_mase:.3f} "
            f"| {r.bottom_bias:+.3f} |"
        )
    lines += ["", "## Interval coverage", ""]
    for level, d in res["intervals"].items():
        lines.append(f"- {level}% nominal: overall coverage {d['overall_coverage']:.3f}")
    lines += [
        "",
        "## Inventory policies",
        "",
        "| policy | fill rate | stockout days | avg on hand | overstock share | total cost |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for p in res["inventory"]["policies"]:
        lines.append(
            f"| {p['policy']} | {p['fill_rate']:.4f} | {p['stockout_day_rate']:.4f} | "
            f"{p['avg_on_hand_units']:.0f} | {p['overstock_share']:.3f} | {p['total_cost']:.0f} |"
        )
    return "\n".join(lines) + "\n"


__all__ = ["RECON_METHODS", "ExperimentConfig", "quick_config", "run_experiment"]
