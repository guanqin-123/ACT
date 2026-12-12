#===- act/back_end/dual_tf/kernels.py - Kernel policy for bound passes ---====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.
#===---------------------------------------------------------------------===#
# One owner for how the forward and backward bound passes map onto kernels.
#===---------------------------------------------------------------------===#

"""Kernel policy for the dual bound passes.

Layer handlers share a fixed signature, so the policy travels in context
variables that the BaB entry point sets from ``DualConfig``: ``fast_kernels``
(one-call Conv2D backward, fused ReLU relaxation) and ``interval_conv``
(Triton interval Conv2D in the forward pass, rounded outward so it contains the
exact result). With every switch off each handler runs its reference
implementation unchanged.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from act.back_end.utils import pair_2d

_FAST: ContextVar[bool] = ContextVar("act_fast_kernels", default=False)
_INTERVAL: ContextVar[bool] = ContextVar("act_interval_conv", default=False)


@dataclass(frozen=True, slots=True)
class ConvGeometry:
    """Spatial parameters for an ungrouped convolution."""

    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]


ConvArgs = tuple[tuple[int, int], tuple[int, int], tuple[int, int], int]
"""(height, width) stride, padding and dilation, and groups."""

CONV_TRANSPOSE_BUDGET_BYTES = 1 << 30
"""Largest block of a backward Conv2D result one conv_transpose2d call writes under the fast policy."""


@contextmanager
def fast_kernels(enabled: bool, *, interval_conv: bool = False) -> Iterator[None]:
    """Run the enclosed bound passes under the given kernel switches."""
    token = _FAST.set(enabled)
    interval = _INTERVAL.set(interval_conv)
    try:
        yield
    finally:
        _INTERVAL.reset(interval)
        _FAST.reset(token)


def conv_transpose_rows(rows: int, row_numel: int, element_size: int) -> int | None:
    """Rows per conv_transpose2d call in a backward Conv2D pass, or None for the reference.

    Every call returns a full ``[rows, in_channels, H, W]`` block whatever the
    output channels it reads, so the fast policy bounds memory by splitting rows:
    each call writes at most the byte budget into the preallocated result.
    """
    if not _FAST.get():
        return None
    return max(1, min(rows, CONV_TRANSPOSE_BUDGET_BYTES // max(1, row_numel * element_size)))


def relu_relax_backward(v: torch.Tensor, l: torch.Tensor, u: torch.Tensor,
                        alpha: torch.Tensor | None, M: int
                        ) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused ReLU relaxation for ``v [B*M, n]`` and bounds ``[B, n]``, or None for the reference.

    ``alpha`` is ``[B, n]``, ``[B, 1, n]`` or ``[B, M, n]``. The fused kernel
    runs under the fast policy on CUDA when the bounds need no gradient.
    """
    if not _FAST.get() or not v.is_cuda or l.requires_grad or u.requires_grad:
        return None
    from act.back_end.dual_tf.triton_relu import relu_relax

    rows = None if alpha is None else alpha.reshape(-1, v.shape[-1])
    return relu_relax(v, l, u, rows, M)


def _conv_eligible(input: torch.Tensor, args: ConvArgs, *others: torch.Tensor) -> bool:
    return (
        _INTERVAL.get() and input.is_cuda and args[3] == 1
        and input.dtype in (torch.float32, torch.float64)
        and not torch.is_autocast_enabled()
        and all(t.device == input.device and t.dtype == input.dtype for t in others)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (input, *others)))
    )


def rigorous_interval_conv(
    endpoints: tuple[torch.Tensor, torch.Tensor],
    affine: tuple[torch.Tensor, torch.Tensor | None],
    args: ConvArgs,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Enclose the original endpoint tensors without rounding them to float32 c/r first."""
    lower, upper = endpoints
    weight, bias = affine
    if not _conv_eligible(lower, args, upper, weight, *(() if bias is None else (bias,))):
        return None
    from act.back_end.dual_tf.triton_interval_conv import interval_conv

    return interval_conv(endpoints, affine, ConvGeometry(*map(pair_2d, args[:3])))


def interval_conv_enabled(weight: torch.Tensor, args: ConvArgs) -> bool:
    """Whether to pack linear-track coefficients for the interval kernel."""
    return _conv_eligible(weight, args)


def rounded_linear_conv_supported(
    coordinates: torch.Tensor, weight: torch.Tensor, args: ConvArgs,
) -> bool:
    """Coefficient-wise outward rounding is monotone only on nonnegative coordinates."""
    return not (_conv_eligible(coordinates, args, weight) and bool((coordinates < 0).any()))
