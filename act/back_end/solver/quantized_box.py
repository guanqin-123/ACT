"""Candidate-only local affine recovery for a packed, scalar Q/DQ model.

The true integer codes are evaluated in the forward pass. The local model
holds quantization residuals fixed at the reference point (straight-through
derivative) and linearizes smooth operations there. Its box optimum is a
proposal, never a bound. Only an independently replayed witness may end BaB.
"""
from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import nn


@dataclass(frozen=True)
class LocalObjective:
    anchor: torch.Tensor
    coefficients: torch.Tensor
    pre_quantization: float
    quantizers: int

    def candidates(self, lower: torch.Tensor, upper: torch.Tensor) -> Iterator[torch.Tensor]:
        """Solve the local linear objective on nested boxes about the anchor."""
        a = self.coefficients
        for radius in (1., .5, .25):
            endpoint = torch.where(a > 0, upper, torch.where(a < 0, lower, self.anchor))
            x = endpoint if radius == 1. else torch.lerp(self.anchor, endpoint, radius)
            yield x.clamp(lower, upper)


@torch.enable_grad()
def local_objective(model: nn.Module, lower: torch.Tensor, upper: torch.Tensor,
                    maximize: bool = True) -> LocalObjective | None:
    """Use the input to the last scalar quantizer to escape a clipped output.

    This implementation runs in ACT's single-instance process. Hooks are
    removed before any candidate is evaluated, even on an exception.
    """
    layers = [m for m in model.modules() if type(m).__name__ == 'OnnxQuantizeLinear']
    if (not layers or model.training or lower.ndim != 2 or lower.shape[0] != 1
            or lower.shape != upper.shape or not lower.is_floating_point()
            or any(m.scale.numel() != 1 for m in layers)):
        return None
    if not bool((torch.isfinite(lower) & torch.isfinite(upper) & (lower <= upper)).all()):
        return None
    anchor = (lower.detach()*.5 + upper.detach()*.5).requires_grad_(True)
    last = None
    calls = 0

    def residual(module, args, code):
        nonlocal last, calls
        last = args[0]
        calls += 1
        # Keep exactly the rounded code value, differentiate only the proxy.
        scaled = last / module.scale
        return code.detach() + (scaled - scaled.detach())

    with ExitStack() as stack:
        for layer in layers:
            stack.enter_context(layer.register_forward_hook(residual))
        y = model(anchor)
    if (last is None or last.numel() != 1 or not last.requires_grad
            or not isinstance(y, torch.Tensor) or y.numel() != 1):
        return None
    a, = torch.autograd.grad(last.sum(), anchor, allow_unused=True)
    if a is None or not bool(torch.isfinite(a).all() & torch.isfinite(last).all() & (a != 0).any()):
        return None
    return LocalObjective(anchor.detach(), a.detach() if maximize else -a.detach(), last.item(), calls)


def recover_boxes(model: nn.Module, lower: torch.Tensor, upper: torch.Tensor,
                  objective: LocalObjective, maximize: bool = True,
                  depth: int = 5) -> Iterator[torch.Tensor]:
    """Try a few smaller input boxes if the root's linear objective misses.

    Select the end of each interval preferred by the local objective, retain
    the specified fraction of its width, and linearize at the new box center.
    Evaluate the new support direction on the subbox and on the original box.
    The result never restricts the proof search or modifies the original bounds.
    """
    yield from objective.candidates(lower, upper)
    for keep in (.75, .5, .875):
        lo, hi, obj = lower, upper, objective
        for _ in range(depth):
            widths = hi - lo
            a = obj.coefficients
            lo, hi = (torch.where(a > 0, hi - keep * widths, lo).clamp(lo, hi),
                      torch.where(a < 0, lo + keep * widths, hi).clamp(lo, hi))
            obj = local_objective(model, lo, hi, maximize)
            if obj is None:
                break
            yield next(obj.candidates(lo, hi))
            yield next(obj.candidates(lower, upper))
            yield obj.anchor
