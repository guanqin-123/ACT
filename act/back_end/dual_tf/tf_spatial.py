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
from .tf_forward import (
    Frame, LinearBound, _compose_forward, _lin_bound_lane_chunk, _run_lanes,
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


def _image(
    layer: Layer, g: _Geometry, lo: torch.Tensor, hi: torch.Tensor, *, coefficients: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose the two tracks as W times centre ± |W| times half-difference.

    For symbolic columns, the pair is a lower and an upper affine expression.
    Their individual coefficients need not be ordered. Apply the bias only
    to the intercepts, never to the coefficients of the input coordinates.
    """
    if lo.shape != hi.shape or lo.ndim != 2 or lo.shape[1] != prod(g.source):
        raise ValueError(f"{layer.kind} input width differs from declared shape")
    conv = F.conv1d if len(g.stride) == 1 else F.conv3d
    weight = layer.params["weight"]
    bias = None if coefficients else layer.params.get("bias")
    options = (g.stride, g.padding, g.dilation, g.groups)
    centre = ((lo + hi) * 0.5).reshape(len(lo), *g.source)
    radius = ((hi - lo) * 0.5).reshape(len(lo), *g.source)
    mid = conv(centre, weight, bias, *options)
    # As for Conv2d, keep the nonnegative interval radius away from
    # subtractive Winograd transforms.
    with torch.backends.cudnn.flags(enabled=False):
        spread = conv(radius, weight.abs(), None, *options)
    return (mid - spread).flatten(1), (mid + spread).flatten(1)


def interval_spatial(layer: Layer, box: Bounds) -> tuple[torch.Tensor, torch.Tensor]:
    return _image(layer, _geometry(layer), box.lb.flatten(1), box.ub.flatten(1))


def forward_spatial(
    L: Layer, parent_boxes: list[Bounds], parent_lins: list[LinearBound],
    parent_frames: list[Frame], preds: list[int], post_activation: bool,
    device: torch.device, dtype: torch.dtype,
) -> tuple[Bounds, Bounds, LinearBound, Frame]:
    """Propagate a small explicit relation or reset on the interval image."""
    if len(preds) != 1 or len(parent_boxes) != 1:
        raise ValueError(f"{L.kind} expects one predecessor")
    g = _geometry(L)
    parent, lin, frame = parent_boxes[0], parent_lins[0], parent_frames[0]
    lo, hi = _image(L, g, parent.lb.flatten(1), parent.ub.flatten(1))
    # Never materialize identity on an audio or video frame. Bound the
    # coefficient buffers before any transpose or contiguous allocation.
    propagated = None
    if lin.A_lb is not None and lin.A_ub is not None:
        n = lin.A_lb.shape[-1]
        chunk = _lin_bound_lane_chunk(
            len(lo), max(prod(g.source), prod(g.target)), n, lo, 5, L.id, L.kind.lower())

        def compose(start: int, end: int) -> LinearBound:
            def pack(a: torch.Tensor) -> torch.Tensor:
                return a[start:end].transpose(1, 2).reshape(-1, prod(g.source))

            def unpack(a: torch.Tensor) -> torch.Tensor:
                return a.reshape(end - start, n, -1).transpose(1, 2).contiguous()

            a, b = _image(L, g, pack(lin.A_lb), pack(lin.A_ub), coefficients=True)
            c, d = _image(L, g, lin.b_lb[start:end], lin.b_ub[start:end])
            return LinearBound(unpack(a), c, unpack(b), d)

        if chunk is not None:
            propagated = _run_lanes(len(lo), chunk, compose)
    return _compose_forward(propagated, lo, hi, frame, None, post_activation, device, dtype)


def backward_spatial(
    L: Layer, nu: torch.Tensor, bounds_dict: dict[int, Bounds],
    preds: list[int], M: int = 1, alpha=None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Apply the exact affine transpose to each row in a [B*M, output] tensor."""
    g = _geometry(L)
    if len(preds) != 1 or nu.ndim < 2 or nu.flatten(1).shape[1] != prod(g.target):
        raise ValueError(f"{L.kind} expects one predecessor and the full objective width")
    v = nu.reshape(len(nu), *g.target)
    transpose = F.conv_transpose1d if len(g.stride) == 1 else F.conv_transpose3d
    # The unused tail in each strided forward dimension determines precisely
    # the output padding of its adjoint, including when dilation > 1.
    out = transpose(v, L.params["weight"], None, g.stride, g.padding,
                    g.remainder, g.groups, g.dilation)
    bias = L.params.get("bias")
    # DualSolver subtracts the returned contribution for all affine kinds.
    term = nu.new_zeros(len(nu)) if bias is None else -(v.flatten(2).sum(2) @ bias)
    return [out.flatten(1)], term
