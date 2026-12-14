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
(Triton interval Conv2D, ConvTranspose2D, and its direct FP64 adjoint,
with outward enclosures). With every switch off each handler runs its reference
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


def _transpose_stride(
    x: torch.Tensor, weight: torch.Tensor, *, groups: int, stride=1, padding=0,
    dilation=1, output_padding=0, other: torch.Tensor | None = None,
) -> int | None:
    """Full windows shared by the FP64 transposed image and its adjoint."""
    others = (weight,) if other is None else (weight, other)
    if not _conv_eligible(x, (stride, padding, dilation, groups), *others):
        return None
    if (x.dtype != torch.float64 or x.ndim != 4 or weight.ndim != 4 or type(groups) is not int
            or min(*x.shape, *weight.shape) <= 0 or torch.version.hip is not None):
        return None
    for value in (stride, padding, dilation, output_padding):
        if type(value) is not int and not (isinstance(value, (list, tuple)) and len(value) == 2
                                           and all(type(i) is int for i in value)):
            return None
    sh, sw = pair_2d(stride)
    if (sh != sw or (sh, *weight.shape[-2:]) not in ((2, 4, 4), (1, 3, 3))
            or pair_2d(padding) != (0, 0) or pair_2d(output_padding) != (0, 0)
            or pair_2d(dilation) != (1, 1)):
        return None
    return sh


def interval_transpose_sums(
    lo: torch.Tensor, hi: torch.Tensor, weight: torch.Tensor, *,
    groups: int, stride=1, padding=0, dilation=1, output_padding=0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Dispatch plain, full-window FP64 transpose reductions under --interval-conv."""
    sh = _transpose_stride(lo, weight, groups=groups, stride=stride, padding=padding,
                           dilation=dilation, output_padding=output_padding, other=hi)
    if sh is None or hi.shape != lo.shape or lo.size(1) != weight.size(0):
        return None
    from act.back_end.dual_tf.triton_transpose import transpose_sums

    return transpose_sums(lo, hi, weight, sh)


def interval_transpose_adjoint(
    v: torch.Tensor, weight: torch.Tensor, *, groups: int, stride, padding, dilation,
    output_padding, with_magnitude: bool,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Gather W^T v and, for boxed dual propagation, |W|^T |v| in one pass."""
    step = _transpose_stride(v, weight, groups=groups, stride=stride, padding=padding,
                             dilation=dilation, output_padding=output_padding)
    if step is None or v.size(1) != weight.size(1):
        return None
    k = weight.size(2)
    if any(d < k or (d - k) % step for d in v.shape[-2:]):
        return None
    from act.back_end.dual_tf.triton_transpose import transpose_adjoint

    return transpose_adjoint(v, weight, step, with_magnitude)


def rounded_linear_conv_supported(
    coordinates: torch.Tensor, weight: torch.Tensor, args: ConvArgs,
) -> bool:
    """Coefficient-wise outward rounding is monotone only on nonnegative coordinates."""
    return not (_conv_eligible(coordinates, args, weight) and bool((coordinates < 0).any()))
