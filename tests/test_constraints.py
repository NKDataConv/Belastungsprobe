import torch

import belastungsprobe as bp


def test_original_inside_bounds(tensors):
    lower, upper = bp.PhysicalLimits().bounds(tensors["weather"], tensors["clearsky"])
    assert torch.all(lower <= tensors["weather"]) and torch.all(tensors["weather"] <= upper)


def test_no_irradiance_change_at_night(tensors):
    lower, upper = bp.PhysicalLimits().bounds(tensors["weather"], tensors["clearsky"])
    night = tensors["clearsky"] <= 0
    assert torch.all(lower[..., 0][night] == upper[..., 0][night])


def test_irradiance_below_clearsky_limit(tensors):
    limits = bp.PhysicalLimits()
    _, upper = limits.bounds(tensors["weather"], tensors["clearsky"])
    cap = torch.maximum(limits.clearsky_factor * tensors["clearsky"], tensors["weather"][..., 0])
    assert torch.all(upper[..., 0] <= cap + 1e-4)


def test_generic_bounds_ignore_night(tensors):
    lower, upper = bp.generic_bounds(tensors["weather"], tensors["clearsky"], bp.PhysicalLimits())
    night = tensors["clearsky"] <= 0
    assert torch.all(upper[..., 0][night] > lower[..., 0][night])
