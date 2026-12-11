#===- act/back_end/dual_tf/kernels.py - Kernel policy for bound passes ---====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.
#===---------------------------------------------------------------------===#
# One owner for how the forward and backward bound passes map onto kernels.
#===---------------------------------------------------------------------===#

"""Kernel policy for the dual bound passes.

Layer handlers share a fixed signature, so the policy travels in a context
variable that the BaB entry point sets from ``DualConfig.fast_kernels``. With
the policy off every handler runs its reference implementation unchanged.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_FAST: ContextVar[bool] = ContextVar("act_fast_kernels", default=False)

CONV_TRANSPOSE_BUDGET_BYTES = 1 << 30
"""Largest conv_transpose2d result one call may produce under the fast policy."""


@contextmanager
def fast_kernels(enabled: bool) -> Iterator[None]:
    """Run the enclosed bound passes with the fast kernel policy on or off."""
    token = _FAST.set(enabled)
    try:
        yield
    finally:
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
