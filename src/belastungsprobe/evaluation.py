"""Compare scenarios in energy units: the first building block of the report."""

from __future__ import annotations

import pandas as pd
import torch

from .plausibility import PlausibilityRules, check


def forecast_errors(forecast: torch.Tensor, actual: torch.Tensor) -> dict[str, float]:
    """Errors of hourly forecasts in MW; one hour of 1 MW error is 1 MWh."""
    difference = forecast - actual
    return {
        "MAE [MW]": difference.abs().mean().item(),
        "abs. error [MWh/day]": difference.abs().sum(dim=1).mean().item(),
        "bias [MWh/day]": difference.sum(dim=1).mean().item(),
    }


def compare(
    pipeline,
    scenarios: dict[str, torch.Tensor],
    clearsky: torch.Tensor,
    day_of_year: torch.Tensor,
    actual: torch.Tensor,
    rules: PlausibilityRules | None = None,
    price_eur_per_mwh: float | None = None,
) -> pd.DataFrame:
    """One row per scenario. The first scenario is the reference.

    ``price_eur_per_mwh`` turns the absolute error into a rough cost. A flat
    price is only a placeholder for real imbalance prices (reBAP).
    """
    rows = {}
    for name, weather in scenarios.items():
        with torch.no_grad():
            forecast = pipeline(weather, clearsky, day_of_year)
        row = forecast_errors(forecast, actual)
        row["flagged by checks [%]"] = 100 * check(weather, clearsky, rules)["any"].mean()
        if price_eur_per_mwh is not None:
            row["cost [EUR/day]"] = row["abs. error [MWh/day]"] * price_eur_per_mwh
        rows[name] = row
    table = pd.DataFrame(rows).T
    reference = table["abs. error [MWh/day]"].iloc[0]
    table.insert(2, "error vs. reference [%]", 100 * (table["abs. error [MWh/day]"] / reference - 1))
    return table
