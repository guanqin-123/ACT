#===- act/back_end/dual_tf/triton_relu.py - Fused ReLU relaxation -------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.
#===---------------------------------------------------------------------===#
# Triton kernels for the ReLU relaxation of the backward bound pass.
#===---------------------------------------------------------------------===#

"""One-pass ReLU relaxation for ``dual_relu_backward`` on CUDA.

Computes the same ``(d * nu, sum(min(nu, 0) * intercept over ambiguous
neurons))`` as the reference handler, reading each input once instead of
materializing the masks, slopes and products as full-size temporaries.
Gradients reach ``nu`` and ``alpha``; the interval bounds must not need them.
"""

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _relax_terms(v, l, u, a, HAS_ALPHA: tl.constexpr):
    on = l >= 0
    off = u <= 0
    amb = (l < 0) & (u > 0)
    # Same rule as the reference: no floor on an ambiguous width, unit denominator elsewhere.
    slope = u / tl.where(amb, u - l, 1.0)
    if HAS_ALPHA:
        d = tl.where(v >= 0, a, slope)
        d = tl.where(on, 1.0, d)
        d = tl.where(off, 0.0, d)
    else:
        d = tl.where(amb, slope, tl.where(on, 1.0, 0.0))
    return d, amb, -slope * l


@triton.jit
def _relax_forward(v_ptr, l_ptr, u_ptr, a_ptr, out_ptr, part_ptr, n, M, n_blocks,
                   HAS_ALPHA: tl.constexpr, ALPHA_PER_ROW: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n
    box = (row // M) * n
    v = tl.load(v_ptr + row * n + cols, mask=mask, other=0.0)
    l = tl.load(l_ptr + box + cols, mask=mask, other=0.0)
    u = tl.load(u_ptr + box + cols, mask=mask, other=0.0)
    a = v
    if HAS_ALPHA:
        a = tl.load(a_ptr + (row * n if ALPHA_PER_ROW else box) + cols, mask=mask, other=0.0)
    d, amb, intercept = _relax_terms(v, l, u, a, HAS_ALPHA)
    tl.store(out_ptr + row * n + cols, d * v, mask=mask)
    terms = tl.where(amb, tl.minimum(v, 0.0) * intercept, 0.0)
    tl.store(part_ptr + row * n_blocks + block, tl.sum(terms, axis=0))


@triton.jit
def _relax_backward(g_ptr, gc_ptr, v_ptr, l_ptr, u_ptr, a_ptr, gv_ptr, ga_ptr, n, M,
                    HAS_ALPHA: tl.constexpr, ALPHA_PER_ROW: tl.constexpr,
                    NEED_ALPHA_GRAD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n
    box = (row // M) * n
    v = tl.load(v_ptr + row * n + cols, mask=mask, other=0.0)
    l = tl.load(l_ptr + box + cols, mask=mask, other=0.0)
    u = tl.load(u_ptr + box + cols, mask=mask, other=0.0)
    a = v
    if HAS_ALPHA:
        a = tl.load(a_ptr + (row * n if ALPHA_PER_ROW else box) + cols, mask=mask, other=0.0)
    d, amb, intercept = _relax_terms(v, l, u, a, HAS_ALPHA)
    g = tl.load(g_ptr + row * n + cols, mask=mask, other=0.0)
    gc = tl.load(gc_ptr + row)
    grad_v = g * d + tl.where(amb & (v < 0), gc * intercept, 0.0)
    tl.store(gv_ptr + row * n + cols, grad_v, mask=mask)
    if NEED_ALPHA_GRAD:
        tl.store(ga_ptr + row * n + cols, tl.where(amb & (v >= 0), g * v, 0.0), mask=mask)


class _ReluRelax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v: torch.Tensor, l: torch.Tensor, u: torch.Tensor,
                alpha: torch.Tensor | None, M: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows, n = v.shape
        n_blocks = triton.cdiv(n, _BLOCK)
        out = torch.empty_like(v)
        partial = torch.empty(rows, n_blocks, device=v.device, dtype=v.dtype)
        per_row = alpha is not None and alpha.shape[0] == rows
        _relax_forward[(rows, n_blocks)](
            v, l, u, v if alpha is None else alpha, out, partial, n, M, n_blocks,
            HAS_ALPHA=alpha is not None, ALPHA_PER_ROW=per_row, BLOCK=_BLOCK)
        ctx.save_for_backward(v, l, u, alpha)
        ctx.M, ctx.per_row = M, per_row
        return out, partial.sum(dim=1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_contrib: torch.Tensor | None):
        v, l, u, alpha = ctx.saved_tensors
        rows, n = v.shape
        grad_out = torch.zeros_like(v) if grad_out is None else grad_out.contiguous()
        grad_contrib = (torch.zeros(rows, device=v.device, dtype=v.dtype)
                        if grad_contrib is None else grad_contrib.contiguous())
        need_alpha = alpha is not None and ctx.needs_input_grad[3]
        grad_v = torch.empty_like(v)
        grad_rows = torch.empty_like(v) if need_alpha else grad_v
        _relax_backward[(rows, triton.cdiv(n, _BLOCK))](
            grad_out, grad_contrib, v, l, u, v if alpha is None else alpha, grad_v, grad_rows,
            n, ctx.M, HAS_ALPHA=alpha is not None, ALPHA_PER_ROW=ctx.per_row,
            NEED_ALPHA_GRAD=need_alpha, BLOCK=_BLOCK)
        grad_alpha = None
        if need_alpha:
            grad_alpha = grad_rows if ctx.per_row else grad_rows.view(-1, ctx.M, n).sum(dim=1)
        return grad_v, None, None, grad_alpha, None


def relu_relax(v: torch.Tensor, l: torch.Tensor, u: torch.Tensor,
               alpha: torch.Tensor | None, M: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(d * v, contrib)`` for ``v [B*M, n]``, bounds ``[B, n]``, alpha ``[B*M, n]``, ``[B, n]`` or None."""
    return _ReluRelax.apply(v.contiguous(), l.contiguous(), u.contiguous(),
                            None if alpha is None else alpha.contiguous(), M)
