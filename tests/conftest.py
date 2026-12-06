from __future__ import annotations

import pytest

from demand_forecast_ops import GeneratorConfig, build_hierarchy, generate
from demand_forecast_ops.synthetic import DriftSpec


@pytest.fixture(scope="session")
def small_data():
    return generate(
        GeneratorConfig(
            n_stores=3, n_skus=8, n_days=600, seed=7, drift=DriftSpec(1, "Beverages", 400, 1.5)
        )
    )


@pytest.fixture(scope="session")
def small_hier(small_data):
    return build_hierarchy(small_data.bottom)
