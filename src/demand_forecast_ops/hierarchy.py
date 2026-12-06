"""The forecasting hierarchy: total > store, category > store x category > store x SKU.

A hierarchy is encoded by a summing matrix ``S`` of shape ``(n_all, n_bottom)`` so that every
series in the hierarchy is ``S @ bottom``. Everything downstream (reconciliation, the global
model's aggregate features, per-level metrics) is expressed through ``S``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

LEVELS = ("total", "store", "category", "store_category", "bottom")


@dataclass(frozen=True)
class Hierarchy:
    """Summing matrix plus names and level labels for every series."""

    S: np.ndarray  # (n_all, n_bottom), 0/1
    names: list[str]
    level: np.ndarray  # (n_all,) index into LEVELS
    store: np.ndarray  # (n_all,) integer id, -1 when the series spans stores
    category: np.ndarray  # (n_all,) integer id, -1 when the series spans categories
    n_bottom: int

    @property
    def n_all(self) -> int:
        return self.S.shape[0]

    @property
    def bottom_slice(self) -> slice:
        return slice(self.n_all - self.n_bottom, self.n_all)

    def level_index(self, name: str) -> np.ndarray:
        return np.flatnonzero(self.level == LEVELS.index(name))

    def aggregate(self, bottom: np.ndarray) -> np.ndarray:
        """Aggregate bottom-level data ``(..., n_bottom)`` to all series ``(..., n_all)``."""
        return bottom @ self.S.T


def build_hierarchy(bottom: pd.DataFrame) -> Hierarchy:
    """Build the hierarchy from a frame with ``store``, ``sku`` and ``category`` columns."""
    stores = sorted(bottom["store"].unique())
    cats = sorted(bottom["category"].unique())
    s_id = bottom["store"].map({s: i for i, s in enumerate(stores)}).to_numpy()
    c_id = bottom["category"].map({c: i for i, c in enumerate(cats)}).to_numpy()
    n_b = len(bottom)

    rows: list[np.ndarray] = []
    names: list[str] = []
    level: list[int] = []
    store_id: list[int] = []
    cat_id: list[int] = []

    def add(mask: np.ndarray, name: str, lvl: str, s: int, c: int) -> None:
        rows.append(mask.astype(np.float64))
        names.append(name)
        level.append(LEVELS.index(lvl))
        store_id.append(s)
        cat_id.append(c)

    add(np.ones(n_b, dtype=bool), "total", "total", -1, -1)
    for i, s in enumerate(stores):
        add(s_id == i, f"store={s}", "store", i, -1)
    for j, c in enumerate(cats):
        add(c_id == j, f"cat={c}", "category", -1, j)
    for i, s in enumerate(stores):
        for j, c in enumerate(cats):
            add((s_id == i) & (c_id == j), f"store={s}|cat={c}", "store_category", i, j)
    for b in range(n_b):
        mask = np.zeros(n_b, dtype=bool)
        mask[b] = True
        row = bottom.iloc[b]
        add(mask, f"{row['store']}|{row['sku']}", "bottom", int(s_id[b]), int(c_id[b]))

    return Hierarchy(
        S=np.vstack(rows),
        names=names,
        level=np.array(level),
        store=np.array(store_id),
        category=np.array(cat_id),
        n_bottom=n_b,
    )
