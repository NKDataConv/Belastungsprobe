import torch

import belastungsprobe as bp


def test_clean_data_pass(tensors):
    assert not bp.check(tensors["weather"], tensors["clearsky"])["any"].any()


def test_frozen_values_flagged(tensors):
    frozen = bp.frozen_values(tensors["weather"], from_hour=8)
    assert bp.check(frozen, tensors["clearsky"])["frozen values"].mean() > 0.9


def test_time_shift_moves_values(tensors):
    shifted = bp.time_shift(tensors["weather"], hours=1)
    assert torch.equal(shifted[0, :-1], tensors["weather"][0, 1:])


def test_stale_forecast_repeats_previous_day(tensors):
    stale = bp.stale_forecast(tensors["weather"])
    assert torch.equal(stale[5], tensors["weather"][4])


def test_compare_table(pipeline, tensors):
    t = tensors
    table = bp.compare(pipeline, {"reference": t["weather"], "stale": bp.stale_forecast(t["weather"])},
                       t["clearsky"], t["day_of_year"], t["power"], price_eur_per_mwh=100)
    assert list(table.index) == ["reference", "stale"]
    assert table.loc["reference", "error vs. reference [%]"] == 0
    assert "cost [EUR/day]" in table.columns
