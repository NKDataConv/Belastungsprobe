"""A small but complete day-ahead PV forecast pipeline in PyTorch.

raw weather forecast -> preprocessing -> neural network -> postprocessing -> MW

Preprocessing and postprocessing are written in PyTorch on purpose: then
gradients flow from the forecast all the way back to the *raw* inputs, and
an attack can be computed at the point where data actually enters the
pipeline, not only at the model input.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .data import DailyDataset


class Preprocessor(nn.Module):
    """Feature engineering and scaling for one day (24 hours).

    Features per hour: GHI, temperature, clear-sky GHI, season (sin/cos of
    day of year). Scaling uses mean and standard deviation from the training data.
    """

    n_features_per_hour = 5

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(24 * self.n_features_per_hour))
        self.register_buffer("std", torch.ones(24 * self.n_features_per_hour))

    def features(self, weather, clearsky, day_of_year) -> torch.Tensor:
        angle = 2 * math.pi * day_of_year / 365.25
        season = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)  # (days, 2)
        season = season[:, None, :].expand(-1, 24, -1)
        hourly = torch.cat([weather, clearsky[..., None], season], dim=-1)  # (days, 24, 5)
        return hourly.flatten(start_dim=1)

    @torch.no_grad()
    def fit(self, weather, clearsky, day_of_year) -> "Preprocessor":
        x = self.features(weather, clearsky, day_of_year)
        self.mean.copy_(x.mean(dim=0))
        self.std.copy_(x.std(dim=0).clamp_min(1e-3))
        return self

    def forward(self, weather, clearsky, day_of_year) -> torch.Tensor:
        return (self.features(weather, clearsky, day_of_year) - self.mean) / self.std


class ForecastPipeline(nn.Module):
    """Raw inputs in, PV forecast in MW out (24 values per day)."""

    def __init__(self, capacity_mw: float, hidden: int = 64) -> None:
        super().__init__()
        self.capacity_mw = capacity_mw
        self.preprocessor = Preprocessor()
        n_in = 24 * Preprocessor.n_features_per_hour
        self.model = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 24),
        )

    def forward(self, weather, clearsky, day_of_year) -> torch.Tensor:
        z = self.model(self.preprocessor(weather, clearsky, day_of_year))
        # Postprocessing as in many real pipelines: output between 0 and the
        # installed capacity, and zero at night.
        night = clearsky <= 0
        return torch.sigmoid(z) * self.capacity_mw * (~night)


def train_pipeline(
    data: DailyDataset, epochs: int = 400, learning_rate: float = 3e-3, seed: int = 0
) -> ForecastPipeline:
    """Fit preprocessing and network on ``data`` (full batch, a few seconds on CPU)."""
    torch.manual_seed(seed)
    t = data.tensors()
    pipeline = ForecastPipeline(data.capacity_mw)
    pipeline.preprocessor.fit(t["weather"], t["clearsky"], t["day_of_year"])
    optimizer = torch.optim.Adam(pipeline.parameters(), lr=learning_rate, weight_decay=1e-4)
    target = t["power"] / data.capacity_mw
    pipeline.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        prediction = pipeline(t["weather"], t["clearsky"], t["day_of_year"]) / data.capacity_mw
        loss = torch.mean((prediction - target) ** 2)
        loss.backward()
        optimizer.step()
    pipeline.eval()
    return pipeline
