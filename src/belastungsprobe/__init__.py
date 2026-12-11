"""Belastungsprobe: stress tests for AI energy forecast pipelines."""

from .attacks import AttackResult, pgd_attack, smooth_basis, uniform_shift
from .constraints import PhysicalLimits, generic_bounds
from .data import DailyDataset, load_open_meteo, synthetic_data
from .disturbances import frozen_values, stale_forecast, time_shift
from .evaluation import compare, forecast_errors
from .pipeline import ForecastPipeline, train_pipeline
from .plausibility import PlausibilityRules, check

__version__ = "0.0.1"

__all__ = [
    "AttackResult",
    "DailyDataset",
    "ForecastPipeline",
    "PhysicalLimits",
    "PlausibilityRules",
    "check",
    "compare",
    "forecast_errors",
    "frozen_values",
    "generic_bounds",
    "load_open_meteo",
    "pgd_attack",
    "smooth_basis",
    "stale_forecast",
    "synthetic_data",
    "time_shift",
    "train_pipeline",
    "uniform_shift",
]
