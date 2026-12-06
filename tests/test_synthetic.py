from __future__ import annotations

import numpy as np
import pandas as pd

from demand_forecast_ops import GeneratorConfig, generate
from demand_forecast_ops.calendar import holiday_table, holidays_for_year


def test_holiday_dates_are_correct():
    hol = holidays_for_year(2024)
    assert hol["thanksgiving"] == pd.Timestamp("2024-11-28")
    assert hol["memorial_day"] == pd.Timestamp("2024-05-27")
    assert hol["labor_day"] == pd.Timestamp("2024-09-02")


def test_closed_days_have_zero_sales(small_data):
    tab = holiday_table(small_data.dates)
    closed = tab["is_closed"].to_numpy().astype(bool)
    assert closed.any()
    assert (small_data.sales[closed] == 0).all()


def test_sales_are_nonnegative_integers_and_deterministic(small_data):
    assert (small_data.sales >= 0).all()
    assert np.array_equal(small_data.sales, np.round(small_data.sales))
    again = generate(small_data.config)
    assert np.array_equal(again.sales, small_data.sales)
    other = generate(GeneratorConfig(n_stores=3, n_skus=8, n_days=600, seed=8))
    assert not np.array_equal(other.sales, small_data.sales)


def test_velocity_classes_span_orders_of_magnitude(small_data):
    b = small_data.bottom.assign(
        mean=small_data.sales.mean(axis=0), zero=(small_data.sales == 0).mean(axis=0)
    )
    by = b.groupby("velocity")[["mean", "zero"]].mean()
    assert by.loc["fast", "mean"] > 10 * by.loc["intermittent", "mean"]
    assert by.loc["intermittent", "zero"] > 0.6  # genuinely intermittent


def test_promotions_lift_demand(small_data):
    on = small_data.sales[small_data.promo == 1].mean()
    off = small_data.sales[small_data.promo == 0].mean()
    assert on > 1.15 * off


def test_weekend_seasonality_present(small_data):
    total = small_data.sales.sum(axis=1)
    dow = small_data.dates.dayofweek.to_numpy()
    open_days = total > 0
    assert total[(dow == 5) & open_days].mean() > total[(dow == 0) & open_days].mean()


def test_drift_only_hits_the_target_store_category(small_data):
    spec = small_data.config.drift
    assert spec is not None
    b = small_data.bottom
    hit = ((b["store"] == "S02") & (b["category"] == spec.category)).to_numpy()
    before = small_data.sales[: spec.start_day]
    after = small_data.sales[spec.start_day :]
    ratio = after[:, hit].mean() / before[:, hit].mean()
    ratio_other = after[:, ~hit].mean() / before[:, ~hit].mean()
    assert ratio > 1.3
    assert ratio_other < 1.2


def test_long_frame_shape(small_data):
    df = small_data.to_frame()
    assert len(df) == small_data.sales.size
    assert set(df.columns) == {"date", "store", "sku", "category", "units", "promo"}
