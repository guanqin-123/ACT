# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.
"""Channel-first dual convolution without constructing a dense spatial matrix."""

from dataclasses import dataclass
from math import prod

import torch
import torch.nn.functional as F

from act.back_end.core import Bounds, Layer
from act.back_end.layer_schema import LayerKind
from act.back_end.interval_arithmetic import Ball, guarded_coefficients, outward, reduction_error
from act.back_end.interval_tf.tf_cnn import spatial_pair, spatial_parameters
from .tf_forward import (
    Frame, LinearBound, _box_result, _INTERVAL_SEED, _lin_bound_lane_chunk, _run_lanes,
)


@dataclass(frozen=True)
class _Geometry:
    source: tuple[int, ...]
    target: tuple[int, ...]
    stride: tuple[int, ...]
    padding: tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int
    remainder: tuple[int, ...]


def _geometry(layer: Layer) -> _Geometry:
    """Check the one-sample metadata emitted by torch2act, including all axes."""
    p = layer.params
    rank = {LayerKind.CONV1D.value: 1, LayerKind.CONV3D.value: 3}[layer.kind]
    layout = "NCW" if rank == 1 else "NCDHW"

    def spatial(name: str, default: int) -> tuple[int, ...]:
        raw = p.get(name, default)
        values = tuple(raw) if isinstance(raw, (list, tuple)) else (raw,) * rank
        if len(values) != rank or not all(type(i) is int for i in values):
            raise ValueError(f"{layer.kind} needs {rank} integer {name} values")
        return values

    x, y = layer.get_tuple("input_shape"), layer.get_tuple("output_shape")
    if (len(x) != rank + 2 or len(y) != rank + 2 or x[0] != 1 or y[0] != 1
            or not all(type(i) is int and i > 0 for i in x + y)
            or p.get("padding_mode", "zeros") != "zeros" or p.get("transposed", False)
            or any(spatial("output_padding", 0))
            or p.get("data_format", layout) not in (layout, layout[1:])):
        raise ValueError(f"{layer.kind} requires per-sample {layout} shapes and zero padding")
    stride, padding = spatial("stride", 1), spatial("padding", 0)
    dilation, kernel = spatial("dilation", 1), spatial("kernel_size", 1)
    ci, co, groups = x[1], y[1], p.get("groups", 1)
    bias = p.get("bias")
    if (type(groups) is not int or groups <= 0 or ci % groups or co % groups
            or min(*stride, *kernel, *dilation) <= 0 or min(padding) < 0
            or ci != p["in_channels"] or co != p["out_channels"]
            or tuple(p["weight"].shape) != (co, ci // groups, *kernel)
            or (bias is not None and tuple(bias.shape) != (co,))):
        raise ValueError(f"inconsistent {layer.kind} parameters, channels or weights")
    remainder = []
    for n, out, s, pad, d, k in zip(x[2:], y[2:], stride, padding, dilation, kernel):
        q, r = divmod(n + 2 * pad - d * (k - 1) - 1, s)
        if q + 1 != out:
            raise ValueError(f"inconsistent {layer.kind} output grid")
        remainder.append(r)
    return _Geometry(x[1:], y[1:], stride, padding, dilation, groups, tuple(remainder))


def spatial_image(
    layer: Layer, source: tuple[int, ...], target: tuple[int, ...],
    lo: torch.Tensor, hi: torch.Tensor, lin: LinearBound | None, frame: Frame | None,
    conv, **kw,
) -> tuple[torch.Tensor, torch.Tensor, LinearBound | None]:
    """Propagate endpoints, then optionally a signed affine relation."""
    if lo.shape != hi.shape or lo.ndim != 2 or lo.shape[1] != prod(source):
        raise ValueError(f"{layer.kind} input width differs from declared shape")
    weight, bias = spatial_parameters(layer, lo)

    def image(x: torch.Tensor, y: torch.Tensor, b: torch.Tensor | None) -> tuple[Ball, Ball]:
        a, c = spatial_pair(conv, x.reshape(-1, *source), y.reshape(-1, *source), weight, b, **kw)
        return a.flatten(1), c.flatten(1)

    lower, upper = image(lo, hi, bias)
    lb, ub = outward(lower.lo, lo.dtype, up=False), outward(upper.hi, lo.dtype, up=True)
    if (_INTERVAL_SEED.get() or lin is None or frame is None
            or lin.A_lb is None or lin.A_ub is None):
        return lb, ub, None

    # Never materialize an identity on a video or audio frame. Include
    # double-precision absolute products and error buffers in the budget.
    n = lin.A_lb.shape[-1]
    chunk = _lin_bound_lane_chunk(
        len(lo), max(prod(source), prod(target)), n, lo, 16, layer.id, layer.kind.lower())
    if chunk is None:
        return lb, ub, None

    def compose(start: int, end: int) -> LinearBound | None:
        def pack(a: torch.Tensor) -> torch.Tensor:
            return a[start:end].transpose(1, 2).reshape(-1, prod(source))

        def unpack(a: Ball) -> tuple[torch.Tensor, torch.Tensor]:
            signed = a.reshape(end - start, n, -1).transpose(1, 2)
            return guarded_coefficients(
                signed, frame.box.lb[start:end, None], frame.box.ub[start:end, None], lo.dtype)

        a, b = image(pack(lin.A_lb), pack(lin.A_ub), None)
        c, d = image(lin.b_lb[start:end], lin.b_ub[start:end], bias)
        a_lo, guard_lo = unpack(a)
        a_hi, guard_hi = unpack(b)
        b_lo = outward((c - guard_lo).lo, lo.dtype, up=False)
        b_hi = outward((d + guard_hi).hi, lo.dtype, up=True)
        if not bool((b_lo.isfinite() & b_hi.isfinite()).all()):
            return None
        return LinearBound(a_lo, b_lo, a_hi, b_hi)

    return lb, ub, _run_lanes(len(lo), chunk, compose)


def _image(layer: Layer, box: Bounds, lin=None, frame=None):
    g = _geometry(layer)
    return spatial_image(
        layer, g.source, g.target, box.lb.flatten(1), box.ub.flatten(1), lin, frame,
        F.conv1d if len(g.stride) == 1 else F.conv3d,
        stride=g.stride, padding=g.padding, dilation=g.dilation, groups=g.groups)


def interval_spatial(layer: Layer, box: Bounds) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi, _ = _image(layer, box)
    return lo, hi


def spatial_result(lo, hi, propagated, frame, device, dtype):
    """Only the guarded endpoint image may decide a downstream phase.

    Keep the signed relation for objective evaluation, without intersecting
    the endpoints with an unguarded symbolic dot product.
    """
    if propagated is None:
        return _box_result(lo, hi, device, dtype)
    box = Bounds(lo, hi)
    return box, box, propagated, frame


def forward_spatial(
    L: Layer, parent_boxes: list[Bounds], parent_lins: list[LinearBound],
    parent_frames: list[Frame], preds: list[int], post_activation: bool,
    device: torch.device, dtype: torch.dtype,
) -> tuple[Bounds, Bounds, LinearBound, Frame]:
    if len(preds) != 1 or len(parent_boxes) != 1:
        raise ValueError(f"{L.kind} expects one predecessor")
    result = _image(L, parent_boxes[0], parent_lins[0], parent_frames[0])
    return spatial_result(*result, parent_frames[0], device, dtype)


def spatial_adjoint(
    layer: Layer, v: torch.Tensor, parent: Bounds | None, M: int, adjoint, *, fused=None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Apply a spatial transpose and charge roundoff against the input box.

    Standalone Jacobian/gradient callers can omit bounds. The dual solver
    supplies post-activation bounds so coefficient errors can be priced.
    """
    weight, bias = spatial_parameters(layer, v)
    x, w = v.double(), weight.double()
    pair = fused(x, w, parent is not None) if fused is not None else None
    if pair is None:
        with torch.backends.cudnn.flags(enabled=False), torch.backends.mkldnn.flags(enabled=False):
            coeff = adjoint(x, w).flatten(1)
            if parent is not None:
                magnitude = adjoint(x.abs(), w.abs()).flatten(1)
    else:
        coeff = pair[0].flatten(1)
        if parent is not None:
            magnitude = pair[1].flatten(1)
    if bias is None:
        intercept = Ball(x.new_zeros(len(v)))
    else:
        terms = x.flatten(2) * bias.double()[None, :, None]
        intercept = Ball(terms.sum((1, 2)), reduction_error(terms.abs().sum((1, 2)), terms[0].numel()))
    if parent is None:
        return [coeff.to(v)], -intercept.mid.to(v)
    if M < 1 or len(v) % M or len(parent.lb) not in (1, len(v) // M):
        raise ValueError(f"{layer.kind} objective and input lanes must align")
    taps = v.shape[1] // layer.params.get("groups", 1) * prod(weight.shape[2:])
    a = Ball(coeff, reduction_error(magnitude, taps)).reshape(len(v) // M, M, -1)
    rounded, guard = guarded_coefficients(
        a, parent.lb.flatten(1)[:, None], parent.ub.flatten(1)[:, None], v.dtype)
    lower = outward((intercept - guard.flatten()).lo, v.dtype, up=False)
    # DualSolver subtracts the returned contribution for affine kinds.
    return [rounded.flatten(0, 1)], -lower


def backward_spatial(
    L: Layer, nu: torch.Tensor, bounds_dict: dict[int, Bounds],
    preds: list[int], M: int = 1, alpha=None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Apply the affine transpose to each row in a [B*M, output] tensor."""
    g = _geometry(L)
    if len(preds) != 1 or nu.ndim < 2 or nu.flatten(1).shape[1] != prod(g.target):
        raise ValueError(f"{L.kind} expects one predecessor and the full objective width")
    transpose = F.conv_transpose1d if len(g.stride) == 1 else F.conv_transpose3d

    def adjoint(x, w):
        return transpose(x, w, None, g.stride, g.padding, g.remainder, g.groups, g.dilation)

    return spatial_adjoint(L, nu.reshape(len(nu), *g.target), bounds_dict.get(preds[0]), M, adjoint)
