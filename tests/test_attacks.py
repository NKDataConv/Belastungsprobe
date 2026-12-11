import pytest
import torch

import belastungsprobe as bp


@pytest.fixture(scope="module")
def setup(pipeline, tensors):
    t = tensors
    lower, upper = bp.PhysicalLimits().bounds(t["weather"], t["clearsky"])
    args = (pipeline, t["weather"], t["clearsky"], t["day_of_year"], t["power"])
    return args, lower, upper


def _error(pipeline, weather, t):
    with torch.no_grad():
        return bp.forecast_errors(pipeline(weather, t["clearsky"], t["day_of_year"]), t["power"])


@pytest.mark.parametrize("basis", [None, bp.smooth_basis()])
def test_pgd_stays_inside_bounds_and_hurts(setup, tensors, basis):
    args, lower, upper = setup
    result = bp.pgd_attack(*args, lower, upper, steps=30, basis=basis)
    assert torch.all(result.weather >= lower - 1e-4) and torch.all(result.weather <= upper + 1e-4)
    clean = _error(args[0], tensors["weather"], tensors)["MAE [MW]"]
    attacked = _error(args[0], result.weather, tensors)["MAE [MW]"]
    assert attacked > clean


def test_targeted_attack_lowers_forecast(setup, tensors):
    args, lower, upper = setup
    result = bp.pgd_attack(*args, lower, upper, steps=30, objective="lower", basis=bp.smooth_basis())
    clean = _error(args[0], tensors["weather"], tensors)["bias [MWh/day]"]
    attacked = _error(args[0], result.weather, tensors)["bias [MWh/day]"]
    assert attacked < clean


def test_constrained_attack_passes_physical_checks(setup, tensors):
    args, lower, upper = setup
    result = bp.pgd_attack(*args, lower, upper, steps=30, basis=bp.smooth_basis())
    flags = bp.check(result.weather, tensors["clearsky"])
    assert not flags["irradiance above clear sky"].any()
    assert not flags["negative irradiance"].any()


def test_generic_attack_is_flagged(setup, tensors):
    args, _, _ = setup
    lower, upper = bp.generic_bounds(tensors["weather"], tensors["clearsky"], bp.PhysicalLimits())
    result = bp.pgd_attack(*args, lower, upper, steps=30)
    assert bp.check(result.weather, tensors["clearsky"])["any"].mean() > 0.9


def test_uniform_shift_uses_a_bound(setup):
    args, lower, upper = setup
    shifted = bp.uniform_shift(*args, lower, upper).weather
    assert torch.equal(shifted, lower) or torch.equal(shifted, upper)
