"""Shared prices for the two linear pieces of a residual ReLU."""
from __future__ import annotations

import torch


def residual_prices(eta: torch.Tensor, u: torch.Tensor, slope: torch.Tensor):
    """Return nonnegative prices on -z and +z for eta*(ReLU(z) - slope*z) + u*z."""
    left = (eta * slope - u).clamp_min(0.)
    right = (eta * (1. - slope) + u).clamp_min(0.)
    return left, right


def endpoint_prices(weight: torch.Tensor, u: torch.Tensor, slope: torch.Tensor):
    """Choose eta for free columns and evaluate the actual endpoint prices.

    Clamping the divisors only selects a proposal. The residual coefficient
    left in the box, decided columns and rounding guards belong to the caller.
    """
    needed = torch.minimum(u / slope.clamp_min(1.e-30),
                           -u / (1. - slope).clamp_min(1.e-30))
    eta = torch.maximum(weight, needed)
    return eta, *residual_prices(eta, u, slope)
