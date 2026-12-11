import numpy as np
import pandas as pd

import belastungsprobe as bp
from belastungsprobe.data import hourly_frame


def test_synthetic_shapes(data):
    assert data.weather.shape == (120, 24, 2)
    assert data.clearsky.shape == data.power.shape == (120, 24)
    assert np.all(data.power >= 0) and np.all(data.power <= data.capacity_mw)


def test_no_sun_at_night(data):
    night = data.clearsky <= 0
    assert night.any()
    assert np.all(data.power[night] == 0)


def test_split_in_time(data):
    train, test = data.split("2022-03-01")
    assert train.dates.max() < test.dates.min()
    assert len(train) + len(test) == len(data)


def test_open_meteo_parsing_and_daily_cut():
    times = pd.date_range("2023-06-01", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    payload = {"hourly": {"time": times, "shortwave_radiation": [100.0] * 47 + [None],
                          "temperature_2m": [15.0] * 48}}
    frame = hourly_frame(payload)
    assert str(frame.index.tz) == "UTC"
    combined = frame.add_suffix("_forecast").join(frame.add_suffix("_actual"))
    daily = bp.data.to_daily(combined, *bp.data.KASSEL, capacity_mw=1.0, source="test")
    assert len(daily) == 1  # the second day has a missing hour and is dropped
