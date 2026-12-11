"""Plausibility rules for incoming weather data.

The same physical knowledge that limits the attacks can check data in
operation. The rules here flag whole days. An attack that stays inside the
physical limits passes them; that is exactly the residual risk the report
should make visible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import GHI, TEMPERATURE


@dataclass
class PlausibilityRules:
    clearsky_factor: float = 1.1  # GHI above this multiple of clear-sky is implausible
    tolerance_wm2: float = 10.0  # measurement and rounding tolerance
    temperature_range: tuple[float, float] = (-30.0, 45.0)
    max_temperature_ramp: float = 4.0  # K per hour
    frozen_hours: int = 4  # same daylight GHI value this many hours in a row


def check(weather: torch.Tensor, clearsky: torch.Tensor, rules: PlausibilityRules | None = None) -> dict[str, np.ndarray]:
    """Return one boolean array per rule (True = day flagged), plus ``any``."""
    rules = rules or PlausibilityRules()
    w = torch.as_tensor(weather)
    cs = torch.as_tensor(clearsky)
    ghi, temperature = w[..., GHI], w[..., TEMPERATURE]

    negative = (ghi < -rules.tolerance_wm2).any(dim=1)
    above_clearsky = (ghi > rules.clearsky_factor * cs + rules.tolerance_wm2).any(dim=1)

    t_min, t_max = rules.temperature_range
    temperature_out_of_range = ((temperature < t_min) | (temperature > t_max)).any(dim=1)
    temperature_jump = (temperature.diff(dim=1).abs() > rules.max_temperature_ramp).any(dim=1)

    daylight = cs[:, 1:] > 50
    repeated = (ghi.diff(dim=1).abs() < 1e-6) & daylight
    frozen = _longest_run(repeated) >= rules.frozen_hours - 1

    flags = {
        "negative irradiance": negative,
        "irradiance above clear sky": above_clearsky,
        "temperature out of range": temperature_out_of_range,
        "temperature jump": temperature_jump,
        "frozen values": frozen,
    }
    flags = {name: value.numpy() for name, value in flags.items()}
    flags["any"] = np.logical_or.reduce(list(flags.values()))
    return flags


def _longest_run(mask: torch.Tensor) -> torch.Tensor:
    """Length of the longest run of True per row."""
    run = torch.zeros(mask.shape[0], dtype=torch.long)
    longest = torch.zeros_like(run)
    for column in mask.T:
        run = (run + 1) * column
        longest = torch.maximum(longest, run)
    return longest
