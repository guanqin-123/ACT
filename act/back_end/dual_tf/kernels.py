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
(one-call Conv2D backward, fused ReLU relaxation), ``interval_conv`` (Triton
centre-radius Conv2D in the forward pass) and ``rigorous_rounding`` (outward
rounding of that convolution). With every switch off each handler runs its
reference implementation unchanged.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from act.back_end.utils import pair_2d

_FAST: ContextVar[bool] = ContextVar("act_fast_kernels", default=False)
_INTERVAL: ContextVar[bool] = ContextVar("act_interval_conv", default=False)
_RIGOROUS: ContextVar[bool] = ContextVar("act_rigorous_rounding", default=False)


@dataclass(frozen=True, slots=True)
class ConvGeometry:
    """Spatial parameters for an ungrouped convolution."""

    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]


ConvArgs = tuple[int, int, int, int]

CONV_TRANSPOSE_BUDGET_BYTES = 1 << 30
"""Largest conv_transpose2d result one call may produce under the fast policy."""


@contextmanager
def fast_kernels(enabled: bool, *, interval_conv: bool = False,
                 rigorous_rounding: bool = False) -> Iterator[None]:
    """Run the enclosed bound passes under the given kernel switches."""
    token = _FAST.set(enabled)
    interval = _INTERVAL.set(interval_conv)
    rounding = _RIGOROUS.set(interval_conv and rigorous_rounding)
    try:
        yield
    finally:
        _RIGOROUS.reset(rounding)
        _INTERVAL.reset(interval)
        _FAST.reset(token)


def conv_transpose_chunk(rows: int, in_numel: int, out_channels: int,
                         element_size: int, reference_chunk: int) -> int:
    """Output channels per conv_transpose2d call in a backward Conv2D pass.

    The reference splits every layer into ``reference_chunk``-channel calls.
    The fast policy uses one call, splitting only as far as needed to keep
    each call's ``[rows, in_numel]`` result within the byte budget.
    """
    if not _FAST.get():
        return reference_chunk
    result_bytes = rows * in_numel * element_size
    pieces = max(1, -(-result_bytes // CONV_TRANSPOSE_BUDGET_BYTES))
    return -(-out_channels // pieces)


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
        and (input.dtype == torch.float32 or (_RIGOROUS.get() and input.dtype == torch.float64))
        and (_RIGOROUS.get() or torch.cuda.get_device_capability(input.device)[0] >= 8)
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
    if not _RIGOROUS.get() or not _conv_eligible(lower, args, upper, weight,
                                                *(() if bias is None else (bias,))):
        return None
    from act.back_end.dual_tf.triton_interval_conv import centre_radius_conv

    return centre_radius_conv(endpoints, affine, ConvGeometry(*map(pair_2d, args[:3])),
                              rigorous=True, endpoints=True)


def fast_interval_conv(
    inputs: tuple[torch.Tensor, torch.Tensor],
    affine: tuple[torch.Tensor, torch.Tensor | None],
    args: ConvArgs,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the fused fast interval or None when the reference owns the operation."""
    centre, radius = inputs
    weight, bias = affine
    if _RIGOROUS.get() or not _conv_eligible(centre, args, radius, weight,
                                             *(() if bias is None else (bias,))):
        return None
    from act.back_end.dual_tf.triton_interval_conv import centre_radius_conv

    return centre_radius_conv(inputs, affine, ConvGeometry(*map(pair_2d, args[:3])))


def fast_conv_spread(radius: torch.Tensor, weight: torch.Tensor, args: ConvArgs) -> torch.Tensor | None:
    """Return only the radius convolution, leaving the linear track's centre to cuDNN."""
    if _RIGOROUS.get() or not _conv_eligible(radius, args, weight):
        return None
    from act.back_end.dual_tf.triton_interval_conv import radius_conv

    return radius_conv(radius, weight, ConvGeometry(*map(pair_2d, args[:3])))


def interval_conv_enabled(weight: torch.Tensor, args: ConvArgs) -> bool:
    """Whether to pack linear-track coefficients for the interval kernel."""
    return _conv_eligible(weight, args)


def rounded_linear_conv_supported(
    coordinates: torch.Tensor, weight: torch.Tensor, args: ConvArgs,
) -> bool:
    """Coefficient-wise outward rounding is monotone only on nonnegative coordinates."""
    return not (_RIGOROUS.get() and _conv_eligible(coordinates, args, weight)
                and bool((coordinates < 0).any()))
