"""Build the static demo page for demand-forecast-ops into site/.

Charts are the committed output of `make demo` (docs/*.png). Tables carry the README's
results, and the build asserts the headline figures against docs/results.json so the page
cannot drift from the committed run. Standard library only.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import (chart_card, code, fig_img, flow, hbar, page, section, stats, table, write_site)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
assert R["synthetic"] is True
acc = {(a["method"], a["recon"]): a for a in R["accuracy"]}
assert round(acc[("lgbm", "base")]["bottom_wape"], 3) == 0.348
assert round(acc[("snaive", "base")]["bottom_wape"], 3) == 0.549
assert round(acc[("ets", "base")]["bottom_wape"], 3) == 0.413, "AutoETS"

hero = stats(
    [
        ("0.348", "bottom-level WAPE for the selected global LightGBM, vs 0.549 for seasonal naive"),
        ("99.47%", "fill rate of the forecast-driven policy, with 0.77% stockout days"),
        ("39% less", "inventory than a days-of-cover rule at the same fill rate"),
        ("8 days", "for the drift monitor to alarm on an injected +35% demand shift"),
    ]
)

arch = flow(
    nodes={
        "data": ("Daily sales panel", "6 stores x 24 SKUs, 1,095 days", 0, 0),
        "feat": ("Causal features", "lags, calendar, planned promos", 1, 0),
        "fc": ("Base forecasts", "seasonal naive, AutoETS, LightGBM", 2, 0),
        "rec": ("Reconciliation", "bottom-up, OLS, MinT shrink", 2, 1),
        "int": ("Conformal intervals", "pooled by level and velocity", 1, 1),
        "inv": ("Order-up-to policy", "safety stock from the intervals", 0, 1),
        "sim": ("Inventory simulation", "fill rate, stockouts, overstock, cost", 0, 2),
        "drift": ("CUSUM drift monitor", "on scaled forecast error", 2, 2),
    },
    edges=[("data", "feat", None), ("feat", "fc", None), ("fc", "rec", None), ("rec", "int", None), ("int", "inv", None), ("inv", "sim", None), ("rec", "drift", None)],
    mobile_order=["data", "feat", "fc", "rec", "int", "inv", "sim", "drift"],
)

wape_svg = hbar(
    [("seasonal naive", 0.549, "#e0707a"), ("AutoETS", 0.413, "#8fb3ff"), ("global LightGBM", 0.348, "#6d9bff")],
    vmax=0.6, title="Bottom-level WAPE by model", fmt="{:.3f}", label_w=180,
)
pol = R["inventory"]["policies"]
assert [round(p["total_cost"]) for p in pol[:3]] == [13771, 16013, 4870], [p["total_cost"] for p in pol]
assert round(pol[2]["fill_rate"], 4) == 0.9947
cost_svg = hbar(
    [("days-of-cover rule", pol[0]["total_cost"], "#e0707a"), ("moving average + z", pol[1]["total_cost"], "#e0707a"), ("LightGBM + conformal", pol[2]["total_cost"], "#6d9bff")],
    vmax=17000, title="Holding plus lost-margin cost by policy", fmt="{:,.0f}", label_w=190,
)

acc_tbl = table(
    ["Model", "Reconciliation", "Bottom WAPE", "Bottom MASE", "Total WAPE"],
    [
        ["Seasonal naive", "(already coherent)", "0.549", "1.112", "0.095"],
        ["AutoETS", "base", "0.413", "0.874", "0.070"],
        ["AutoETS", "MinT shrink", "0.411", "0.872", "0.070"],
        ["<strong>Global LightGBM</strong>", "<strong>base (selected)</strong>", "<strong>0.348</strong>", "<strong>0.788</strong>", "<strong>0.057</strong>"],
        ["Global LightGBM", "bottom-up", "0.348", "0.788", "0.056"],
        ["Global LightGBM", "MinT shrink", "0.349", "0.788", "0.055"],
    ],
    numeric=(2, 3, 4),
)
int_tbl = table(
    ["Nominal coverage", "Observed coverage", "Width / demand, total", "Width / demand, store x SKU"],
    [["80%", "81.2%", "0.21", "1.14"], ["90%", "90.9%", "0.27", "1.49"]],
    numeric=(1, 2, 3),
)
inv_tbl = table(
    ["Policy", "Fill rate", "Stockout-day rate", "Avg. units on hand", "Overstock share", "Holding + lost-margin cost"],
    [
        ["Days-of-cover rule (+3 days)", "96.83%", "3.96%", "8,605", "17.2%", "13,771"],
        ["Moving average + z sigma sqrt(P), z = 1.645", "95.94%", "3.33%", "8,176", "17.3%", "16,013"],
        ["<strong>LightGBM + conformal safety stock (tau = 0.95)</strong>", "<strong>99.47%</strong>", "<strong>0.77%</strong>", "<strong>8,635</strong>", "<strong>14.8%</strong>", "<strong>4,870</strong>"],
    ],
    numeric=(1, 2, 3, 4, 5),
)

# Caveats already stated in README Limitations / Design tradeoffs / Drift monitoring.
limits = (
    "<h3>Limits</h3>"
    "<ul class=\"tight\">"
    "<li>All numbers are from synthetic data. The generator has intermittency, promotions, holidays, a hierarchy and a regime shift, but it is not a retailer's own history.</li>"
    "<li>The inventory simulation uses uncensored demand. Real point-of-sale is truncated by stockouts.</li>"
    "<li>The drift monitor alarmed on 10 of 23 streams with no injected shift (20 alarms over 182 monitored days). With these settings it is too sensitive to page a planner on its own.</li>"
    "<li>LightGBM plus MinT was not the method selected on the calibration window; reconciliation still produces a coherent plan, but was not a large accuracy win at the SKU level on this panel.</li>"
    "</ul>"
)

body = ""
body += section("plain", "In plain language", "<p>Stores lose sales when a shelf is empty and tie up cash when it is overfull. Ordering by a fixed number of days of stock ignores promotions and holidays. This project predicts demand for each product in each store, with a range for how wrong the prediction could be, and turns that into an order quantity. On synthetic retail data its forecast error was 0.348 against 0.549 for a repeat-last-week baseline, it kept 99.47% of demand in stock, and it held 39% less inventory than the simple stock-days rule at the same service level. It also raised an alarm within 8 days when demand in one store jumped by 35%.</p>")
body += section(
    "what",
    "What it does",
    "<p>Retail and wholesale teams still plan a lot of replenishment off a trailing average plus a fixed number of days of cover. That rule does not see promotions or holidays, or that a slow-moving SKU and a weekly staple have different uncertainty. "
    "This pipeline forecasts at every level of the store by product hierarchy, reconciles the levels so the numbers add up, wraps the forecast in conformal prediction intervals, turns the intervals into a reorder-point and safety-stock policy, "
    "and monitors forecast error for drift.</p>"
    "<p>The point is a decision you can score: fill rate, stockouts, overstock and cost, in a simulation that gives every policy the same starting stock and the same demand.</p>",
)
body += section("arch", "Architecture", arch, "Features use only data up to the forecast day. Model selection uses calibration origins only, before any evaluation number is computed.")
body += section(
    "results",
    "Results",
    hero
    + "<p>6 stores x 24 SKUs (144 bottom-level series, 179 in the full hierarchy) over 1,095 days, with promotions, holidays, intermittent demand and an injected +35% demand shift in store S03 Beverages from day 970. "
    "A 14-day forecast every week: 8 calibration origins, then 26 evaluation origins. Seed 42.</p>"
    + "<h3>Forecast accuracy</h3>"
    + chart_card("Bottom-level WAPE (lower is better)", wape_svg, "The global model cuts bottom-level WAPE by 36% versus seasonal naive and 16% versus AutoETS. It was selected on the calibration origins.")
    + acc_tbl
    + fig_img("img/accuracy.png", "Bottom-level WAPE by model and reconciliation")
    + fig_img("img/forecast_total.png", "Total units per day with a 90% conformal interval")
    + "<h3>Prediction intervals</h3>"
    + int_tbl
    + "<p>Coverage lands on the nominal rate. Intervals are much tighter at the total than at a single SKU, which is what the hierarchy is for.</p>"
    + "<h3>Inventory: stockouts and overstock</h3>"
    + inv_tbl
    + chart_card("Holding plus lost-margin cost by policy", cost_svg, "Identical starting stock and demand, 26 weekly review cycles, 3-day lead time, 7-day review.")
    + "<p>The default-knob table is not the fair comparison, because a policy can buy fill rate with inventory. Along each baseline's safety-stock sweep: at the same 99.47% fill rate the days-of-cover rule would need 14,216 units on hand, "
    "so the forecast policy holds 39% less. At the same inventory, the days-of-cover rule fills 96.86% and loses 7,882 units versus 1,342 for the forecast policy, an 83% reduction in lost units.</p>"
    + fig_img("img/inventory_frontier.png", "Fill rate against average inventory for every safety setting")
    + "<h3>Drift monitoring</h3>"
    + "<p>The CUSUM alarmed on the shifted stream 8 days after the injected +35% shift, with no alarm on it before. "
    "False alarms on unshifted streams are listed under Limits below.</p>"
    + fig_img("img/drift_monitor.png", "CUSUM of scaled forecast error")
    + limits,
    "All data is synthetic. No real sales records are used.",
    synthetic=True,
)
body += section(
    "run",
    "Run it",
    code(
        "git clone https://github.com/cdtalley/demand-forecast-ops.git\n"
        "cd demand-forecast-ops\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev]"\n\n'
        "make demo     # writes docs/results.json, docs/report.md and the charts"
    ),
)

html_text = page(
    repo="demand-forecast-ops",
    title="demand-forecast-ops: hierarchical forecasts turned into reorder decisions",
    tagline="Forecasts you can score on service level and holding cost, not just on error.",
    lede="A hierarchical demand forecast, reconciled and wrapped in conformal intervals, driving a reorder-point policy that is simulated against two common baselines. All results are from synthetic retail data.",
    sections=body,
    desc="Hierarchical demand forecasting with conformal intervals, a safety-stock policy and drift monitoring, scored on fill rate and cost. Synthetic data. By Drake Talley.",
    kicker="demand-forecast-ops / live demo",
)
imgs = [ROOT / "docs" / n for n in ("accuracy.png", "forecast_total.png", "inventory_frontier.png", "drift_monitor.png")]
favicons = [ROOT / "docs" / n for n in ("favicon.ico", "favicon.svg")]
write_site(ROOT / "site", html_text, copy=imgs, favicons=favicons)
print("wrote site/index.html", len(html_text), "bytes")
