"""demand-forecast-ops: hierarchical demand forecasts that end in inventory decisions."""

from .backtest import Backtest, BacktestConfig, run_backtest
from .experiment import ExperimentConfig, quick_config, run_experiment
from .hierarchy import Hierarchy, build_hierarchy
from .inventory import InventoryConfig
from .reconcile import reconcile, shrink_covariance
from .synthetic import DriftSpec, GeneratorConfig, SalesData, generate

__all__ = [
    "Backtest",
    "BacktestConfig",
    "DriftSpec",
    "ExperimentConfig",
    "GeneratorConfig",
    "Hierarchy",
    "InventoryConfig",
    "SalesData",
    "build_hierarchy",
    "generate",
    "quick_config",
    "reconcile",
    "run_backtest",
    "run_experiment",
    "shrink_covariance",
]
__version__ = "0.1.0"
