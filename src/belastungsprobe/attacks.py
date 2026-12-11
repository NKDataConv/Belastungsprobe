"""Attacks on the raw inputs of a forecast pipeline.

Threat model: an attacker can change the weather forecast before it enters
the pipeline (for example at a compromised data supplier or interface),
but only so far that the data still look plausible. The bounds come from
:mod:`belastungsprobe.constraints`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

OBJECTIVES = ("error", "lower", "higher")


@dataclass
class AttackResult:
    weather: torch.Tensor  # manipulated raw inputs, same shape as the original
    history: list[float] = field(default_factory=list)  # objective per step


def smooth_basis(n_steps: int = 24, n_basis: int = 8) -> torch.Tensor:
    """Gaussian bumps spread over the day, shape (n_steps, n_basis).

    A manipulation built from a few of them changes smoothly from hour to
    hour, like a real forecast deviation, instead of jumping back and forth.
    """
    t = torch.arange(n_steps, dtype=torch.float32)[:, None]
    centers = torch.linspace(0, n_steps - 1, n_basis)[None, :]
    width = (n_steps - 1) / (n_basis - 1)
    return torch.exp(-0.5 * ((t - centers) / width) ** 2)


def _objective(forecast, actual, objective: str) -> torch.Tensor:
    """The quantity the attacker wants to increase."""
    if objective == "error":  # forecast as far as possible from reality
        return torch.mean((forecast - actual) ** 2)
    if objective == "lower":  # forecast as low as possible
        return -forecast.mean()
    if objective == "higher":  # forecast as high as possible
        return forecast.mean()
    raise ValueError(f"objective must be one of {OBJECTIVES}")


def pgd_attack(
    pipeline,
    weather: torch.Tensor,
    clearsky: torch.Tensor,
    day_of_year: torch.Tensor,
    actual: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    objective: str = "error",
    steps: int = 100,
    basis: torch.Tensor | None = None,
    step_scale: float = 2.5,
) -> AttackResult:
    """Projected gradient descent (PGD) on the raw inputs.

    In every step the gradient of the attacker's objective with respect to
    the input is computed through the whole pipeline. The input moves a
    small step in the direction of the gradient's sign and is then pushed
    back inside ``[lower, upper]``.

    With ``basis`` (see :func:`smooth_basis`) the change is not chosen
    freely per hour but as a weighted sum of smooth curves.
    """
    pipeline.eval()
    x = weather.detach()
    lower, upper = lower.detach(), upper.detach()
    half_width = (upper - lower) / 2

    if basis is None:
        coefficients = torch.zeros_like(x)
        step = step_scale * half_width / steps

        def manipulated(c):
            return torch.clamp(x + c, lower, upper)
    else:
        coefficients = torch.zeros(x.shape[0], basis.shape[1], x.shape[2])
        scale = half_width.amax(dim=1, keepdim=True)  # per day and variable
        step = step_scale * scale / steps

        def manipulated(c):
            change = torch.einsum("tk,dkv->dtv", basis, c)
            return torch.clamp(x + change, lower, upper)

    history = []
    for _ in range(steps):
        coefficients.requires_grad_(True)
        value = _objective(pipeline(manipulated(coefficients), clearsky, day_of_year), actual, objective)
        (gradient,) = torch.autograd.grad(value, coefficients)
        with torch.no_grad():
            coefficients = coefficients + step * gradient.sign()
            if basis is None:  # exact projection onto the box
                coefficients = manipulated(coefficients) - x
            else:  # keep the weights in a sensible range
                coefficients = torch.clamp(coefficients, -2 * scale, 2 * scale)
        history.append(value.item())

    with torch.no_grad():
        return AttackResult(weather=manipulated(coefficients), history=history)


def uniform_shift(
    pipeline, weather, clearsky, day_of_year, actual, lower, upper
) -> AttackResult:
    """Naive comparison: every value moved to its upper or lower bound.

    Uses the same budget as the gradient attack, but without looking at the
    model. Both directions are tried and the one with the larger error is kept.
    """
    with torch.no_grad():
        candidates = [upper, lower]
        errors = [_objective(pipeline(c, clearsky, day_of_year), actual, "error").item() for c in candidates]
    best = max(range(2), key=lambda i: errors[i])
    return AttackResult(weather=candidates[best].clone(), history=[errors[best]])
