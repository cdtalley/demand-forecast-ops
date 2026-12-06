"""Retail calendar: holidays, store-closed days and calendar features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    """The n-th `weekday` (Mon=0) of a month. n=-1 means the last one."""
    first = pd.Timestamp(year=year, month=month, day=1)
    if n > 0:
        offset = int((weekday - first.weekday()) % 7)
        return pd.Timestamp(year=year, month=month, day=1 + offset + 7 * (n - 1))
    last = first + pd.offsets.MonthEnd(0)
    offset = int((last.weekday() - weekday) % 7)
    return pd.Timestamp(year=year, month=month, day=last.day - offset)


def holidays_for_year(year: int) -> dict[str, pd.Timestamp]:
    """Retail-relevant US holidays for a calendar year."""
    return {
        "new_year": pd.Timestamp(year=year, month=1, day=1),
        "memorial_day": _nth_weekday(year, 5, 0, -1),
        "july_4": pd.Timestamp(year=year, month=7, day=4),
        "labor_day": _nth_weekday(year, 9, 0, 1),
        "thanksgiving": _nth_weekday(year, 11, 3, 4),
        "christmas_eve": pd.Timestamp(year=year, month=12, day=24),
        "christmas": pd.Timestamp(year=year, month=12, day=25),
    }


CLOSED_HOLIDAYS = ("thanksgiving", "christmas")


def holiday_table(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-day holiday features: flag, store-closed flag and distance to the next holiday.

    Everything here is a function of the date alone, so it is known arbitrarily far in the
    future and is safe to use as a forecast covariate.
    """
    years = range(dates.min().year, dates.max().year + 2)
    named = [(name, ts) for y in years for name, ts in holidays_for_year(y).items()]
    hol_dates = pd.DatetimeIndex(sorted(ts for _, ts in named))
    closed_dates = {ts for name, ts in named if name in CLOSED_HOLIDAYS}
    is_hol = dates.isin(hol_dates)
    is_closed = np.array([d in closed_dates for d in dates])
    pos = hol_dates.searchsorted(dates)
    days_to_next = np.minimum((hol_dates[np.minimum(pos, len(hol_dates) - 1)] - dates).days, 30)
    prev_pos = np.maximum(hol_dates.searchsorted(dates, side="right") - 1, 0)
    days_since = np.minimum((dates - hol_dates[prev_pos]).days, 30)
    return pd.DataFrame(
        {
            "is_holiday": is_hol.astype(np.int8),
            "is_closed": is_closed.astype(np.int8),
            "days_to_holiday": days_to_next.astype(np.int16),
            "days_since_holiday": days_since.astype(np.int16),
        },
        index=dates,
    )


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar covariates for each date (all known in advance)."""
    doy = dates.dayofyear.to_numpy()
    out = holiday_table(dates)
    out["dow"] = dates.dayofweek.astype(np.int8)
    out["month"] = dates.month.astype(np.int8)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["dom"] = dates.day.astype(np.int8)
    return out
