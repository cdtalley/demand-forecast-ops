"""Synthetic store x SKU daily sales with the features that make real retail data hard.

The generator is deliberately messy: weekly and yearly seasonality that differs by category,
holiday lifts and store closures, promotions with a post-promo dip, store and SKU scale
differences of three orders of magnitude, intermittent slow movers, and an optional regime
shift injected into one store x category so the drift monitor has something real to find.

No real sales records are used. Every number in this repo's README comes from this generator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calendar import calendar_features, holidays_for_year

CATEGORIES = ("Beverages", "Dairy", "Snacks", "Produce")

# Weekly profile (Mon..Sun) per category.
_WEEKLY = {
    "Beverages": [0.85, 0.85, 0.9, 0.95, 1.15, 1.3, 1.2],
    "Dairy": [1.05, 0.95, 0.95, 1.0, 1.1, 1.2, 0.95],
    "Snacks": [0.85, 0.85, 0.9, 1.0, 1.2, 1.3, 1.1],
    "Produce": [0.9, 0.9, 0.95, 1.0, 1.15, 1.25, 1.1],
}
# (yearly amplitude, day of year of the peak)
_YEARLY = {
    "Beverages": (0.35, 200),
    "Dairy": (0.05, 20),
    "Snacks": (0.15, 335),
    "Produce": (0.25, 190),
}
# holiday -> (days of lift before and on the date, multiplier)
_HOLIDAY_LIFT: dict[str, dict[str, tuple[int, float]]] = {
    "Beverages": {"july_4": (3, 1.8), "memorial_day": (2, 1.5), "labor_day": (2, 1.4)},
    "Dairy": {"thanksgiving": (3, 1.5), "christmas_eve": (2, 1.4)},
    "Snacks": {"memorial_day": (2, 1.3), "july_4": (2, 1.4), "christmas_eve": (3, 1.3)},
    "Produce": {"thanksgiving": (3, 1.7), "christmas_eve": (2, 1.3), "july_4": (2, 1.3)},
}
# base daily units for each velocity class
_VELOCITY_BASE = {"fast": 18.0, "medium": 6.0, "slow": 1.5, "intermittent": 0.25}
_VELOCITY_DISPERSION = {"fast": 12.0, "medium": 8.0, "slow": 4.0, "intermittent": 2.0}


@dataclass(frozen=True)
class DriftSpec:
    """A sustained demand shift in one store x category (e.g. a competitor closes nearby)."""

    store_index: int
    category: str
    start_day: int
    multiplier: float


@dataclass(frozen=True)
class GeneratorConfig:
    n_stores: int = 6
    n_skus: int = 24
    n_days: int = 1095
    start: str = "2023-01-01"
    seed: int = 42
    drift: DriftSpec | None = field(default=None)


@dataclass
class SalesData:
    """Bottom-level daily unit sales plus the metadata needed to forecast and plan inventory."""

    sales: np.ndarray  # (n_days, n_bottom) units
    promo: np.ndarray  # (n_days, n_bottom) 0/1, planned in advance so known at forecast time
    dates: pd.DatetimeIndex
    bottom: pd.DataFrame  # one row per bottom series: store, sku, category, unit_cost, price
    config: GeneratorConfig

    @property
    def n_days(self) -> int:
        return self.sales.shape[0]

    def to_frame(self) -> pd.DataFrame:
        """Long format: date, store, sku, category, units, promo."""
        n_days, n_bottom = self.sales.shape
        return pd.DataFrame(
            {
                "date": np.repeat(self.dates.to_numpy(), n_bottom),
                "store": np.tile(self.bottom["store"].to_numpy(), n_days),
                "sku": np.tile(self.bottom["sku"].to_numpy(), n_days),
                "category": np.tile(self.bottom["category"].to_numpy(), n_days),
                "units": self.sales.ravel().astype(np.int64),
                "promo": self.promo.ravel().astype(np.int8),
            }
        )


def _holiday_lift(dates: pd.DatetimeIndex, category: str) -> np.ndarray:
    lift = np.ones(len(dates))
    for year in range(dates.min().year, dates.max().year + 1):
        for name, ts in holidays_for_year(year).items():
            if name not in _HOLIDAY_LIFT[category]:
                continue
            lead, mult = _HOLIDAY_LIFT[category][name]
            gap = (ts - dates).days
            lift[(gap >= 0) & (gap <= lead)] *= mult
    return lift


def _promo_schedule(rng: np.random.Generator, n_days: int, rate: float) -> tuple[np.ndarray, ...]:
    """Weekly-flyer style promo windows with a lift factor and a short post-promo dip."""
    promo = np.zeros(n_days, dtype=np.int8)
    lift = np.ones(n_days)
    dip = np.ones(n_days)
    day = int(rng.integers(5, 40))
    while day < n_days:
        length = 7
        factor = rng.uniform(1.3, 2.0)
        end = min(day + length, n_days)
        promo[day:end] = 1
        lift[day:end] = factor
        dip[end : min(end + 4, n_days)] = 0.85
        day = end + int(rng.integers(int(21 / rate), int(70 / rate)))
    return promo, lift, dip


def generate(config: GeneratorConfig | None = None) -> SalesData:
    """Generate hierarchical sales for `n_stores` stores and `n_skus` SKUs."""
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, periods=cfg.n_days, freq="D")
    cal = calendar_features(dates)
    closed = cal["is_closed"].to_numpy().astype(bool)
    t_idx = np.arange(cfg.n_days)

    # SKU master data. Velocity classes are assigned in fixed proportions, then shuffled.
    shares = [("fast", 0.25), ("medium", 0.34), ("slow", 0.25), ("intermittent", 0.16)]
    velocity: list[str] = []
    for name, share in shares:
        velocity += [name] * max(1, round(share * cfg.n_skus))
    velocity = (velocity + ["medium"] * cfg.n_skus)[: cfg.n_skus]
    rng.shuffle(velocity)  # type: ignore[arg-type]
    sku_ids = [f"SKU{i + 1:03d}" for i in range(cfg.n_skus)]
    sku_cat = [CATEGORIES[i % len(CATEGORIES)] for i in range(cfg.n_skus)]
    unit_cost = np.round(rng.lognormal(mean=1.0, sigma=0.5, size=cfg.n_skus), 2)
    price = np.round(unit_cost * rng.uniform(1.25, 1.7, size=cfg.n_skus), 2)
    sku_base = np.array([_VELOCITY_BASE[v] * rng.lognormal(0, 0.3) for v in velocity])
    store_ids = [f"S{i + 1:02d}" for i in range(cfg.n_stores)]
    store_mult = rng.lognormal(0, 0.3, size=cfg.n_stores)

    cat_dow = {c: np.array(_WEEKLY[c])[cal["dow"].to_numpy()] for c in CATEGORIES}
    cat_year = {
        c: 1
        + _YEARLY[c][0] * np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - _YEARLY[c][1]) / 365.25)
        for c in CATEGORIES
    }
    cat_hol = {c: _holiday_lift(dates, c) for c in CATEGORIES}
    growth = 1 + 0.05 * t_idx / 365.25

    rows: list[dict[str, object]] = []
    sales_cols: list[np.ndarray] = []
    promo_cols: list[np.ndarray] = []
    for s_i, store in enumerate(store_ids):
        for k_i, sku in enumerate(sku_ids):
            cat = sku_cat[k_i]
            affinity = rng.lognormal(0, 0.35)
            rate = 0.4 if velocity[k_i] == "intermittent" else 1.0
            promo, lift, dip = _promo_schedule(rng, cfg.n_days, rate)
            mu = (
                sku_base[k_i] * store_mult[s_i] * affinity
                * cat_dow[cat] * cat_year[cat] * cat_hol[cat] * growth * lift * dip
            )  # fmt: skip
            drift = cfg.drift
            if drift and drift.store_index == s_i and drift.category == cat:
                mu = np.where(t_idx >= drift.start_day, mu * drift.multiplier, mu)
            mu = np.where(closed, 0.0, mu)
            shape = _VELOCITY_DISPERSION[velocity[k_i]]
            rate_draw = rng.gamma(shape, 1.0 / shape, size=cfg.n_days)  # overdispersion
            units = rng.poisson(mu * rate_draw)
            sales_cols.append(units.astype(np.float64))
            promo_cols.append(promo)
            rows.append(
                {
                    "store": store,
                    "sku": sku,
                    "category": cat,
                    "velocity": velocity[k_i],
                    "unit_cost": float(unit_cost[k_i]),
                    "price": float(price[k_i]),
                }
            )
    return SalesData(
        sales=np.column_stack(sales_cols),
        promo=np.column_stack(promo_cols),
        dates=dates,
        bottom=pd.DataFrame(rows),
        config=cfg,
    )
