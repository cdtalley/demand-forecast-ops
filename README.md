# demand-forecast-ops

**[Live demo: https://demand-forecast-ops.vercel.app](https://demand-forecast-ops.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://demand-forecast-ops.vercel.app)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Bad forecasts by product and store create stockouts in one aisle and overstock in the next. This turns a hierarchical forecast into a reorder decision you can score on service and holding cost.**

Retail and wholesale teams still plan a lot of replenishment off a trailing average plus a fixed number of days of cover. That rule does not see promotions, holidays, or the fact that a slow-moving SKU and a weekly staple do not have the same uncertainty. `demand-forecast-ops` is an end-to-end pipeline: a panel forecast at every level of the store × product hierarchy, reconciled so the numbers add up, conformal prediction intervals, a reorder-point / safety-stock policy, and a drift monitor on forecast error.

Everything below was generated and measured in this repository on **synthetic data**. No real sales records are used.

![Total units per day with a 90% conformal interval](docs/forecast_total.png)

## In plain language

Stores lose sales when a shelf is empty and tie up cash when it is overfull. Ordering by a fixed number of days of stock ignores promotions and holidays. This project predicts demand for each product in each store, with a range for how wrong the prediction could be, and turns that into an order quantity. On synthetic retail data its forecast error was 0.348 against 0.549 for a repeat-last-week baseline, it kept 99.47% of demand in stock, and it held 39% less inventory than the simple stock-days rule at the same service level. It also raised an alarm within 8 days when demand in one store jumped by 35%.

## Who pays for this

| Buyer | The decision it improves |
|---|---|
| **Retailers** | How much of each SKU to send to each store this week |
| **Wholesale distributors** | What to hold in a regional DC so a customer order does not go short |
| **Food and beverage companies** | Production and deployment into a short shelf-life network, where a miss is either a stockout or spoilage |

In all three, the costly mistakes are the same: a stockout that loses a sale (and often a customer), and inventory that sits past the window in which it would have sold.

## Production context

This project grew out of Drake Talley's data science work at SentriLock (2022–2025) on access-event time series: daily and weekly patterns in when lockboxes were opened, a large panel of related series, and the same requirement that a forecast use only what was known at the origin. The methods here are the retail version of that problem, a hierarchy of store and product series, an honest rolling-origin backtest, and a decision at the end of the forecast.

Those production systems are not in this repository. Every number in [Results](#results-synthetic-data) comes from running this code on the synthetic generator.

## Architecture

```mermaid
flowchart LR
    A[Synthetic daily sales<br/>store x SKU] --> B[Causal features<br/>lags, calendar, planned promo]
    B --> C[Base forecasts]
    C --> C1[Seasonal naive]
    C --> C2[AutoETS]
    C --> C3[Global LightGBM]
    C1 --> D[Hierarchical reconciliation<br/>bottom-up, OLS, MinT shrink]
    C2 --> D
    C3 --> D
    D --> E[Split-conformal intervals]
    D --> F[Order-up-to + safety stock]
    F --> G[Inventory simulation<br/>fill rate, stockouts, overstock, cost]
    D --> H[CUSUM on forecast error]
    E --> R[results.json, charts, report.md]
    G --> R
    H --> R
```

| Stage | Module | What it does |
|---|---|---|
| Data | `synthetic.py`, `calendar.py` | A store × SKU panel with weekly and yearly seasonality, holiday lifts and store closures, promotions with a post-promo dip, intermittent demand, and an optional regime shift in one store × category |
| Features | `features.py` | Trailing lags and rolling stats computed from days `≤ t` only. Calendar and planned promotions are known in advance and are the only target-day covariates |
| Forecasts | `models.py` | Seasonal naive, per-series AutoETS (statsforecast), and one global LightGBM model for every series and horizon |
| Hierarchy | `hierarchy.py`, `reconcile.py` | Summing matrix `S`, plus bottom-up, OLS and MinT-shrink reconciliation. MinT is an own implementation, tested against its defining properties |
| Backtest | `backtest.py`, `metrics.py` | Weekly rolling origins, 14-day horizon, WAPE / MASE / bias at every level. Model selection uses only calibration origins |
| Intervals | `intervals.py` | Split-conformal bands from matured forecast errors, pooled by hierarchy level and, at the bottom, by velocity tercile |
| Inventory | `inventory.py` | Periodic-review order-up-to policy, compared with a days-of-cover rule and a textbook moving-average + zσ√P rule, swept across safety settings |
| Drift | `drift.py` | Two-sided CUSUM on scaled forecast error for every store × category stream |
| Report | `experiment.py`, `cli.py` | End-to-end run that writes `docs/` |

## Design tradeoffs

- **No future leakage, by construction.** History features at day `t` are computed from `y[: t + 1]` only. The global model refuses to train on a target past its cutoff. The test suite corrupts every day after an origin and asserts that forecasts issued at or before that origin do not change.
- **A global model, not 144 separate ones.** Fast and intermittent SKUs differ by two orders of magnitude, so each series is scaled by its own trailing level and the model is trained under a Tweedie objective that can represent zeros. Calendar features, planned promotions and a year-over-year term are the covariates a local ETS model cannot use.
- **Direct multi-horizon forecasts.** The model predicts day `t+h` directly for each `h` in 1..14 rather than rolling one-step forecasts forward. That avoids feeding its own errors back in as features.
- **Reconciliation is required for planning, not always for accuracy.** A store total that does not equal the sum of its SKUs cannot be used as a buy plan. Bottom-up is the simple coherent baseline; MinT shrink is the minimum-variance combination given a residual covariance (Wickramasuriya, Athanasopoulos, Hyndman 2019). On this panel, seasonal naive is already coherent (it copies a coherent history), MinT helps AutoETS slightly, and LightGBM plus MinT is a touch better at the total but not at the SKU level. The reported inventory study uses the method picked on *calibration* origins, which was LightGBM without reconciliation.
- **Intervals are conformal, not Gaussian.** Safety stock and service-level claims need a coverage guarantee that does not assume a distribution. Each origin is scored with the scaled absolute errors of earlier origins whose entire horizon has already been observed.
- **Inventory comparisons are made at equal service or equal stock, not at arbitrary defaults.** A policy that holds more inventory will almost always stock out less. The headline reductions interpolate each baseline along its own safety-stock sweep so the comparison is at the same fill rate or the same average on-hand.
- **The simulation uses uncensored demand.** The generator's demand is what the forecaster and the inventory simulator both see. Real point-of-sale is truncated by stockouts, so a production version needs a censored-demand model before the same policy is trusted on store data.
- **Drift monitoring is a detector, not a retrainer.** A two-sided CUSUM on scaled forecast error is simple enough to explain to an operator. It caught the injected shift quickly on this panel, and it also alarmed on streams where no shift was planted. Those false alarms are reported with the hit, not tuned away after the fact.

## Results (synthetic data)

The generator builds **6 stores × 24 SKUs** (144 bottom-level series, 179 in the full hierarchy) over **1,095 days**, with four categories, four velocity classes, promotions, holidays and an injected +35% demand shift in store S03 × Beverages starting on day 970. The backtest issues a 14-day forecast every week: **8 calibration origins** used only to set conformal quantiles, pick the forecast method and warm up the drift monitor, then **26 evaluation origins**. Seed 42.

Every number below is produced by `make demo` and saved to [`docs/results.json`](docs/results.json) and [`docs/report.md`](docs/report.md).

### Forecast accuracy

WAPE and MASE at the store × SKU level, plus WAPE of the chain total. Lower is better. MASE is scaled by each series' in-sample seasonal-naive MAE, so 1.0 is "no better than last week."

| Model | Reconciliation | Bottom WAPE | Bottom MASE | Total WAPE |
|---|---|---:|---:|---:|
| Seasonal naive | (already coherent) | 0.549 | 1.112 | 0.095 |
| AutoETS | base | 0.413 | 0.874 | 0.070 |
| AutoETS | MinT shrink | 0.411 | 0.872 | 0.070 |
| **Global LightGBM** | **base (selected)** | **0.348** | **0.788** | **0.057** |
| Global LightGBM | bottom-up | 0.348 | 0.788 | 0.056 |
| Global LightGBM | MinT shrink | 0.349 | 0.788 | 0.055 |

The global model cuts bottom-level WAPE by **36%** versus seasonal naive and by **16%** versus AutoETS. It was selected on the calibration origins, before any evaluation number was computed.

![Bottom-level WAPE by model and reconciliation](docs/accuracy.png)

### Prediction intervals

Split-conformal intervals, calibrated on matured origins only:

| Nominal coverage | Observed coverage | Width / demand at the total | Width / demand at store × SKU |
|---|---:|---:|---:|
| 80% | 81.2% | 0.21 | 1.14 |
| 90% | 90.9% | 0.27 | 1.49 |

Coverage lands on the nominal rate. Intervals are much tighter at the total than at a single SKU, which is what the hierarchy is for: you can plan a store or a category with a narrower band than any one item.

### Inventory: stockouts and overstock

Three policies, identical starting stock, identical demand, 26 weekly review cycles, a 3-day lead time and a 7-day review (10-day protection period):

| Policy | Fill rate | Stockout-day rate | Avg. units on hand | Overstock share | Holding + lost-margin cost |
|---|---:|---:|---:|---:|---:|
| Days-of-cover rule (+3 days) | 96.83% | 3.96% | 8,605 | 17.2% | 13,771 |
| Moving average + zσ√P (z = 1.645) | 95.94% | 3.33% | 8,176 | 17.3% | 16,013 |
| **LightGBM + conformal safety stock (τ = 0.95)** | **99.47%** | **0.77%** | **8,635** | **14.8%** | **4,870** |

The default-knob table is not the comparison that matters, because a policy can buy fill rate with inventory. Interpolating each baseline along its safety-stock sweep:

- **At the same 99.47% fill rate**, the days-of-cover rule would have needed **14,216** units on hand. The forecast policy holds **39% less inventory**.
- **At the same inventory**, the days-of-cover rule fills **96.86%** of demand and loses **7,882** units, versus **1,342** for the forecast policy: an **83%** reduction in lost units. The textbook z-policy fills **96.42%** and loses **8,983** units (an **85%** reduction). It never reached a 99.47% fill rate in the sweep (z up to 5).
- The same conformal rule run on weaker forecasts holds much more stock to reach a similar fill: **12,826** units with seasonal naive and **11,739** with AutoETS, versus **8,635** with LightGBM. Forecast quality, not just the inventory rule, is what cuts the overstock.

![Fill rate against average inventory for every safety setting](docs/inventory_frontier.png)

### Drift monitoring

A +35% demand shift was injected into store S03 × Beverages on day 970. The CUSUM, whose reference mean and spread come only from the calibration weeks, alarmed on that stream **8 days** later, with no alarm on it before the shift.

It also alarmed on **10 of the 23** streams that had no injected shift (20 alarms over 182 monitored days). The detector is sensitive enough to catch a real regime change quickly, and too sensitive, with these settings, to be used as a standalone page-the-planner alert on this panel. That is a real limit of the current monitor, not a number that was tuned away after the evaluation run.

![CUSUM of scaled forecast error](docs/drift_monitor.png)

## Quickstart

```bash
git clone https://github.com/cdtalley/demand-forecast-ops.git
cd demand-forecast-ops
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make test        # pytest
make lint        # ruff check + ruff format --check
make quick       # small configuration, about 15 seconds
python examples/quickstart.py
```

The full study that produced the numbers and charts above (about 8–10 minutes):

```bash
make demo        # or: demand-forecast-ops demo --out docs --cache cache
```

Write a synthetic sales file, or run the library yourself:

```bash
demand-forecast-ops generate --out sales.csv --stores 6 --skus 24 --days 1095
```

```python
from demand_forecast_ops import (
    BacktestConfig,
    GeneratorConfig,
    InventoryConfig,
    generate,
    run_backtest,
)
from demand_forecast_ops.experiment import select_forecast
from demand_forecast_ops.inventory import run_inventory_study

data = generate(GeneratorConfig(n_stores=3, n_skus=8, n_days=600, seed=1))
bt = run_backtest(data, BacktestConfig(n_eval=4, n_calib=4, use_ets=False), verbose=False)
model, recon = select_forecast(bt)
table, _, matched = run_inventory_study(
    bt, bt.forecasts[(model, recon)], data.bottom, InventoryConfig()
)
print(table[["fill_rate", "avg_on_hand_units", "total_cost"]])
print(matched["naive_cover_inventory_reduction_at_same_fill"])
```

## Project structure

```
demand-forecast-ops/
├── src/demand_forecast_ops/
│   ├── synthetic.py    # store × SKU generator
│   ├── calendar.py     # holidays and calendar covariates
│   ├── features.py     # causal lags and rolling history
│   ├── models.py       # seasonal naive, AutoETS, global LightGBM
│   ├── hierarchy.py    # summing matrix
│   ├── reconcile.py    # bottom-up, OLS, MinT shrink
│   ├── backtest.py     # rolling-origin evaluation
│   ├── metrics.py      # WAPE, MASE, bias
│   ├── intervals.py    # split-conformal prediction intervals
│   ├── inventory.py    # order-up-to policy and simulation
│   ├── drift.py        # CUSUM monitor
│   ├── experiment.py   # end-to-end study that writes docs/
│   ├── plots.py        # charts
│   └── cli.py          # `demand-forecast-ops generate` and `demo`
├── tests/              # leakage, reconciliation identities, inventory, CLI
├── examples/           # minimal library script
├── docs/               # generated charts, report and results.json
├── Makefile
└── pyproject.toml
```

## Development

```bash
make test    # pytest
make lint    # ruff check + ruff format --check
```

The test suite has 44 tests covering the generator, the no-leakage contract, reconciliation identities (including `GS = I` and MinT reducing squared error under a known covariance), conformal coverage, the inventory simulator, the CUSUM, the CLI and the demo artifacts.

## Limitations

- The data is synthetic. The generator has the features that make retail forecasting hard, intermittency, promotions, holidays, a hierarchy, a regime shift, but it is not a substitute for a retailer's own history.
- Demand in the inventory simulation is uncensored. Real sales stop when the shelf is empty, so observed POS understates true demand during stockouts.
- LightGBM plus MinT was not the method selected on the calibration window. Reconciliation is still the right way to produce a coherent plan; on this panel it was not a large accuracy win at the SKU level.
- The drift monitor's false-alarm rate on this panel is too high for an unsupervised alert. A production version would need a higher threshold, a second confirmation step, or an explicit allowance for promotions.
- Hierarchical MinT uses a shrunk covariance of seasonal-naive residuals, not the residuals of the model being reconciled. That is a common practical choice and it is cheaper, but it is not the theoretically ideal `W`.

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
