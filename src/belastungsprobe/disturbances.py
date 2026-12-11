"""Everyday data errors, described in the same way as attacks.

Each function takes the raw weather inputs ``(days, 24, 2)`` and returns a
disturbed copy. Natural errors and deliberate manipulation can then be run
through the same evaluation and compared in one table.
"""

from __future__ import annotations

import torch

from .data import GHI


def time_shift(weather: torch.Tensor, hours: int = 1) -> torch.Tensor:
    """Values arrive ``hours`` too early, e.g. daylight saving time handled wrongly.

    The shift runs across day boundaries; at the end the last value is repeated.
    """
    flat = weather.reshape(-1, weather.shape[-1])
    shifted = torch.cat([flat[hours:], flat[-1:].expand(hours, -1)]) if hours > 0 else flat
    return shifted.reshape(weather.shape)


def stale_forecast(weather: torch.Tensor, days: int = 1) -> torch.Tensor:
    """The forecast run was not updated: yesterday's forecast is used again."""
    stale = weather.clone()
    stale[days:] = weather[:-days]
    return stale


def frozen_values(weather: torch.Tensor, variable: int = GHI, from_hour: int = 10) -> torch.Tensor:
    """A value stops updating at ``from_hour`` and repeats for the rest of the day."""
    frozen = weather.clone()
    frozen[:, from_hour:, variable] = weather[:, from_hour : from_hour + 1, variable]
    return frozen
