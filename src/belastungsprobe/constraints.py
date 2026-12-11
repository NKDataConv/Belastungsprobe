"""Physical limits for manipulated weather inputs.

A manipulation is only realistic if the manipulated data could have come
from a real weather forecast. Every limit here turns into a lower and an
upper bound per value (day, hour, variable). Attacks search only inside
these bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import GHI, TEMPERATURE


@dataclass
class PhysicalLimits:
    """How far an attacker may move each input, and what physics allows.

    ghi_budget
        Maximum change of irradiance as a fraction of clear-sky GHI. With 0.1,
        noon on a summer day allows about ±85 W/m², night allows nothing.
    clearsky_factor
        Hourly mean GHI stays below this multiple of clear-sky GHI. A bit
        above 1 because broken clouds can briefly raise irradiance.
    min_clearsky_index
        Even under thick clouds some diffuse light arrives, so daytime GHI
        stays above this fraction of clear-sky GHI.
    temperature_budget
        Maximum change of air temperature in kelvin.
    temperature_range
        Plausible range of air temperature in °C.
    """

    ghi_budget: float = 0.10
    clearsky_factor: float = 1.1
    min_clearsky_index: float = 0.02
    temperature_budget: float = 1.0
    temperature_range: tuple[float, float] = (-30.0, 45.0)

    def bounds(self, weather: torch.Tensor, clearsky: torch.Tensor):
        """Lower and upper bound for every value of ``weather`` (days, 24, 2).

        The original value always lies inside the bounds, even if it breaks
        a limit itself (real data are not perfect).
        """
        ghi, temperature = weather[..., GHI], weather[..., TEMPERATURE]
        budget = self.ghi_budget * clearsky
        ghi_low = torch.minimum(torch.maximum(ghi - budget, self.min_clearsky_index * clearsky), ghi)
        ghi_high = torch.maximum(torch.minimum(ghi + budget, self.clearsky_factor * clearsky), ghi)

        t_min, t_max = self.temperature_range
        t_low = torch.minimum(torch.clamp(temperature - self.temperature_budget, min=t_min), temperature)
        t_high = torch.maximum(torch.clamp(temperature + self.temperature_budget, max=t_max), temperature)

        lower = torch.stack([ghi_low, t_low], dim=-1)
        upper = torch.stack([ghi_high, t_high], dim=-1)
        return lower, upper


def generic_bounds(weather: torch.Tensor, clearsky: torch.Tensor, limits: PhysicalLimits):
    """Bounds as a general-purpose attack tool would set them: same nominal
    budget, but a fixed box around every value and no physics.

    The irradiance budget is the day's maximum allowed change, applied to
    every hour, night included.
    """
    ghi_eps = limits.ghi_budget * clearsky.amax(dim=1, keepdim=True).expand_as(clearsky)
    eps = torch.stack([ghi_eps, torch.full_like(ghi_eps, limits.temperature_budget)], dim=-1)
    return weather - eps, weather + eps
