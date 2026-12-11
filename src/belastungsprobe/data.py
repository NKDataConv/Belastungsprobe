"""Input data for the examples: open weather data or a synthetic stand-in.

Every dataset is cut into days of 24 hourly values (UTC). Per day we keep

* ``weather``  - the raw model inputs an attacker could touch:
  forecast global horizontal irradiance (GHI, W/m²) and forecast air
  temperature (°C), shape ``(days, 24, 2)``,
* ``clearsky`` - clear-sky GHI (W/m²), shape ``(days, 24)``. It follows
  from sun position alone, so it is not attackable and serves as the
  physical upper limit for irradiance,
* ``power``    - the PV output that actually occurred (MW), shape ``(days, 24)``.

Irradiance values are hourly means of the *preceding* hour (Open-Meteo
convention), so the clear-sky reference is computed at the middle of each
interval.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib
import torch

KASSEL = (51.32, 9.50)

WEATHER_VARIABLES = ("ghi", "temperature")
GHI, TEMPERATURE = 0, 1

FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
REANALYSIS_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclass
class DailyDataset:
    """Hourly data cut into days. See the module docstring for the fields."""

    weather: np.ndarray
    clearsky: np.ndarray
    power: np.ndarray
    dates: pd.DatetimeIndex
    capacity_mw: float
    source: str

    def __len__(self) -> int:
        return len(self.dates)

    @property
    def day_of_year(self) -> np.ndarray:
        return self.dates.day_of_year.to_numpy()

    def subset(self, index) -> "DailyDataset":
        return DailyDataset(
            weather=self.weather[index],
            clearsky=self.clearsky[index],
            power=self.power[index],
            dates=self.dates[index],
            capacity_mw=self.capacity_mw,
            source=self.source,
        )

    def split(self, test_start: str):
        """Split in time: days before ``test_start`` for training, the rest for testing."""
        is_test = self.dates >= pd.Timestamp(test_start, tz="UTC")
        return self.subset(~is_test), self.subset(is_test)

    def tensors(self) -> dict[str, torch.Tensor]:
        """The arrays as float32 tensors, named like the pipeline arguments."""
        return {
            "weather": torch.tensor(self.weather, dtype=torch.float32),
            "clearsky": torch.tensor(self.clearsky, dtype=torch.float32),
            "day_of_year": torch.tensor(self.day_of_year, dtype=torch.float32),
            "power": torch.tensor(self.power, dtype=torch.float32),
        }


# --- physics ---------------------------------------------------------------


def clearsky_ghi(times: pd.DatetimeIndex, latitude: float, longitude: float) -> np.ndarray:
    """Clear-sky GHI (Ineichen model) for hourly values labelled at interval end."""
    midpoints = times - pd.Timedelta(minutes=30)
    location = pvlib.location.Location(latitude, longitude, tz="UTC")
    return location.get_clearsky(midpoints, model="ineichen")["ghi"].to_numpy()


def pv_power(ghi, temperature, capacity_mw: float) -> np.ndarray:
    """Very simple PV model: horizontal modules, linear temperature loss.

    Good enough to give the forecast model a realistic target. For real
    plants this would be replaced by measured feed-in.
    """
    ghi = np.asarray(ghi, dtype=float)
    cell_temperature = np.asarray(temperature, dtype=float) + ghi / 800.0 * (45.0 - 20.0)
    efficiency = 1.0 - 0.004 * (cell_temperature - 25.0)
    return np.clip(capacity_mw * ghi / 1000.0 * efficiency, 0.0, capacity_mw)


# --- cutting hourly series into days ----------------------------------------


def to_daily(
    frame: pd.DataFrame, latitude: float, longitude: float, capacity_mw: float, source: str
) -> DailyDataset:
    """Turn an hourly frame (UTC index) into a :class:`DailyDataset`.

    Expected columns: ``ghi_forecast``, ``temperature_forecast``, ``ghi_actual``,
    ``temperature_actual``. Days with missing hours are dropped.
    """
    frame = frame.sort_index()
    frame = frame.assign(
        clearsky=clearsky_ghi(frame.index, latitude, longitude),
        power=pv_power(frame["ghi_actual"], frame["temperature_actual"], capacity_mw),
    )
    days = frame.index.floor("D")
    complete = frame.notna().all(axis=1).groupby(days).transform("sum") == 24
    frame = frame[complete.to_numpy()]
    dates = pd.DatetimeIndex(frame.index.floor("D").unique())
    n = len(dates)
    weather = frame[["ghi_forecast", "temperature_forecast"]].to_numpy().reshape(n, 24, 2)
    return DailyDataset(
        weather=weather.astype(np.float32),
        clearsky=frame["clearsky"].to_numpy().reshape(n, 24).astype(np.float32),
        power=frame["power"].to_numpy().reshape(n, 24).astype(np.float32),
        dates=dates,
        capacity_mw=capacity_mw,
        source=source,
    )


# --- open data: Open-Meteo ---------------------------------------------------


def _fetch_json(url: str, params: dict, cache_dir: Path | None) -> dict:
    query = urllib.parse.urlencode(params)
    cache_file = None
    if cache_dir is not None:
        key = hashlib.sha1(f"{url}?{query}".encode()).hexdigest()[:16]
        cache_file = Path(cache_dir) / f"open-meteo-{key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text())
    with urllib.request.urlopen(f"{url}?{query}", timeout=60) as response:
        payload = json.loads(response.read().decode())
    if "hourly" not in payload:
        raise RuntimeError(f"Unexpected answer from {url}: {payload}")
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload))
    return payload


def hourly_frame(payload: dict) -> pd.DataFrame:
    """Parse the ``hourly`` block of an Open-Meteo answer into a frame (UTC index)."""
    hourly = payload["hourly"]
    index = pd.DatetimeIndex(pd.to_datetime(hourly["time"]), name="time").tz_localize("UTC")
    return pd.DataFrame(
        {
            "ghi": pd.to_numeric(hourly["shortwave_radiation"], errors="coerce"),
            "temperature": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
        },
        index=index,
    )


def load_open_meteo(
    latitude: float = KASSEL[0],
    longitude: float = KASSEL[1],
    start: str = "2022-01-01",
    end: str = "2024-12-31",
    capacity_mw: float = 10.0,
    cache_dir: str | Path | None = "data",
) -> DailyDataset:
    """Weather forecasts and reanalysis from Open-Meteo for one site.

    * Model inputs: archived weather forecasts (Historical Forecast API).
    * Target: PV output simulated from reanalysis weather (ERA5, Archive API),
      as a stand-in for measured feed-in, which is rarely open for single plants.

    Data: Open-Meteo.com, licensed under CC BY 4.0.
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start,
        "end_date": end,
        "hourly": "shortwave_radiation,temperature_2m",
        "timezone": "UTC",
    }
    cache = Path(cache_dir) if cache_dir is not None else None
    forecast = hourly_frame(_fetch_json(FORECAST_URL, params, cache))
    actual = hourly_frame(_fetch_json(REANALYSIS_URL, params, cache))
    frame = forecast.add_suffix("_forecast").join(actual.add_suffix("_actual"), how="inner")
    return to_daily(frame, latitude, longitude, capacity_mw, source="Open-Meteo (CC BY 4.0)")


# --- synthetic stand-in ------------------------------------------------------


def _smooth_noise(rng: np.random.Generator, n: int, sd: float, memory: float) -> np.ndarray:
    """AR(1) noise with stationary standard deviation ``sd``."""
    shocks = rng.normal(0.0, sd * np.sqrt(1.0 - memory**2), n)
    out = np.empty(n)
    out[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        out[i] = memory * out[i - 1] + shocks[i]
    return out


def synthetic_data(
    days: int = 3 * 365,
    start: str = "2022-01-01",
    latitude: float = KASSEL[0],
    longitude: float = KASSEL[1],
    capacity_mw: float = 10.0,
    seed: int = 0,
) -> DailyDataset:
    """Synthetic weather with realistic structure, for tests and offline demos.

    Sun position and clear-sky irradiance are real physics; clouds,
    temperature and forecast errors are random processes. Results on this
    data show how the method works, not how vulnerable a real model is.
    """
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    clearsky = clearsky_ghi(times, latitude, longitude)
    day = np.repeat(np.arange(days), 24)
    hour = times.hour.to_numpy()
    season = np.cos(2 * np.pi * (times.day_of_year.to_numpy() - 172) / 365.25)  # 1 in June

    # Cloudiness: one level per day (clearer in summer) plus hourly variation.
    daily_level = rng.beta(2.0, 1.6, days)
    level = np.clip(daily_level[day] + 0.12 * season, 0.05, 1.0)
    k_actual = np.clip(level + _smooth_noise(rng, days * 24, 0.12, 0.7), 0.03, 1.05)
    # Forecast error: day-wide bias plus smooth hourly deviation.
    k_error = rng.normal(0.0, 0.08, days)[day] + _smooth_noise(rng, days * 24, 0.08, 0.8)
    k_forecast = np.clip(k_actual + k_error, 0.03, 1.05)

    # Temperature: season + daily cycle (larger on clear days) + weather anomaly.
    amplitude = 2.0 + 5.0 * level
    temperature_actual = (
        9.0
        + 9.0 * season
        + amplitude * np.cos(2 * np.pi * (hour - 13) / 24)
        + _smooth_noise(rng, days * 24, 3.0, 0.995)
    )
    temperature_forecast = temperature_actual + _smooth_noise(rng, days * 24, 0.8, 0.9)

    frame = pd.DataFrame(
        {
            "ghi_forecast": clearsky * k_forecast,
            "temperature_forecast": temperature_forecast,
            "ghi_actual": clearsky * k_actual,
            "temperature_actual": temperature_actual,
        },
        index=times,
    )
    return to_daily(frame, latitude, longitude, capacity_mw, source="synthetic")
