"""Spatial FP64 support on a single input box.

A patch is specified by its top left offset and the stride of its seed cell.
Clipping at *every* layer prevents padding from acquiring bias or a ReLU
residual. Both the fixed chord and paired lower-bound paths use this grid.
"""
from dataclasses import dataclass
from functools import cached_property
from math import prod
from time import monotonic

import torch
import torch.nn.functional as F

from act.back_end.core import Bounds
from act.back_end.dual_tf.tf_forward import _conv_args
from act.back_end.layer_schema import LayerKind as K
from act.back_end.replay_arithmetic import _allowance, _lower_trial, _outward


def check_deadline(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("spatial replay deadline")


def join_patches(a, b):
    """Add two square patches with the same centre and batch layout."""
    if a.size(-1) < b.size(-1):
        a, b = b, a
    gap = a.size(-1) - b.size(-1)
    if (gap % 2 or a.shape[:2] != b.shape[:2] or a.size(-2) != a.size(-1)
            or b.size(-2) != b.size(-1)):
        raise ValueError("misaligned residual patches")
    return a + F.pad(b, (gap // 2,) * 4)


@dataclass(frozen=True)
class _Patch:
    lid: int
    shape: tuple[int, int, int]
    step: int
    side: int
    origin: tuple[int, int]
    parents: tuple[int, ...]


def conv_output_shape(layer, shape):
    """Return the checked CHW image of an odd square convolution, if eligible."""
    p = layer.params
    stride, pad, dilation, groups = _conv_args(layer)
    out, channels, kh, kw = p["weight"].shape
    if (groups != 1 or dilation != (1, 1) or kh != kw or kh % 2 != 1
            or min(pad) < 0 or stride[0] != stride[1] or stride[0] < 1
            or p.get("padding_mode", "zeros") != "zeros"
            or channels != shape[0] or tuple(p["input_shape"]) != (1, *shape)):
        return None
    result = (out, *((d + 2 * padding - kh) // stride[0] + 1
                     for d, padding in zip(shape[1:], pad, strict=True)))
    if min(result) < 1 or tuple(p["output_shape"]) != (1, *result):
        return None
    return result


def _plan(root, parent):
    """Check the spatial prefix, then determine support sizes before allocation."""
    seed = root.order[1]
    net = root.net
    shape = tuple(net.by_id[seed].params["lb"].shape)
    if len(shape) != 4 or shape[0] != 1 or parent == seed:
        return None
    shapes = {seed: shape[1:]}
    order = root.order[2:root.order.index(parent) + 1]
    for lid in order:
        layer, preds = net.by_id[lid], net.preds[lid]
        if not preds or (layer.kind != K.ADD and len(preds) != 1):
            return None
        shape = shapes[preds[0]]
        if any(shapes[parent_id] != shape for parent_id in preds):
            return None
        if layer.kind == K.CONV2D:
            shape = conv_output_shape(layer, shape)
            if shape is None:
                return None
        elif layer.kind not in (K.BIAS, K.SCALE, K.RELU, K.ADD):
            return None
        if prod(shape) != len(layer.out_vars):
            return None
        shapes[lid] = shape

    return patch_plan(root, parent, shapes, compact=True)


def patch_plan(root, parent, shapes, *, compact=False):
    """Walk the checked prefix backwards, keeping only ancestors of the query.

    The compact pass may defer to a full row for large or misaligned patches.
    Paired refinement has already checked the layout and uses a layer-wide
    error bound. Keep its complete paths, including inactive channels.
    """
    seed = root.order[1]
    net = root.net
    order = root.order[1:root.order.index(parent) + 1]
    pending = {parent: (1, 1, (0, 0))}
    steps = []
    for lid in reversed(order):
        if lid not in pending:
            continue
        step, side, origin = pending.pop(lid)
        _, h, w = shapes[lid]
        if compact and side * side > h * w:
            return None  # A dense pass is cheaper and keeps the original reduction limit.
        # Only a proven zero ReLU output eliminates an edge. Keep its
        # consumer, including any bias and its rounding charge.
        preds = () if lid == seed else tuple(
            p for p in net.preds[lid] if not compact or p not in root._zero_relus)
        steps.append(_Patch(lid, shapes[lid], step, side, origin, preds))
        layer = net.by_id[lid]
        if layer.kind == K.CONV2D:
            (stride, _), padding, _, _ = _conv_args(layer)
            kernel = layer.params["weight"].size(-1)
            origin = tuple(stride * x - p for x, p in zip(origin, padding, strict=True))
            step, side = step * stride, (side - 1) * stride + kernel
        elif layer.kind == K.AVGPOOL2D:
            # The forward replay accepts only nonoverlapping 2x2 pools.
            origin = tuple(2 * x for x in origin)
            step, side = 2 * step, 2 * side
        for pred in preds:
            if pred in pending:
                other_step, other_side, other_origin = pending[pred]
                # Symmetric padding requires exactly coincident centres.
                # Use doubled coordinates so even windows need no rounding.
                if other_step != step or any(2 * a + side != 2 * b + other_side
                                             for a, b in zip(origin, other_origin, strict=True)):
                    if compact:
                        return None
                    raise ValueError("misaligned spatial routes")
                if other_side >= side:
                    continue
            pending[pred] = (step, side, origin)
    if pending:
        raise ValueError("unconsumed local support paths")
    return steps


class _Grid:
    """Gather NCHW fields using a shared spatial index, never wrapped pixels."""

    def __init__(self, patch, row, col):
        _, h, w = patch.shape
        offset = torch.arange(patch.side, device=row.device)
        r = row[:, None, None] * patch.step + (offset + patch.origin[0])[None, :, None]
        c = col[:, None, None] * patch.step + (offset + patch.origin[1])[None, None, :]
        self.valid = ((r >= 0) & (r < h) & (c >= 0) & (c < w))[:, None]
        self.size = h * w
        self._row, self._col, self._width = r, c, w

    @cached_property
    def index(self):
        # Convolution-only grids use the boundary mask without a gather.
        return (self._row * self._width + self._col).clamp(0, self.size - 1)

    def gather(self, v):
        return v.reshape(-1, self.size).T[self.index].permute(0, 3, 1, 2)


def patch_batch(steps):
    """Limit the largest expanded FP64 route to 64 MiB, subject to one cell."""
    peak = max(p.shape[0] * p.side**2 for p in steps)
    return max(1, min(1024, (8 << 20) // peak))


def cell_coordinates(ids, shape):
    """Convert flat CHW indices to per-axis coordinates without symbolic shapes."""
    _, height, width = shape
    lines = ids // width
    return lines // height, lines % height, ids % width


def patch_support(root, steps, channel, row, col, *, scales=None, alpha=None):
    """Propagate a sparse cell objective and account for all rounding charges.

    With alpha, the first half prices z and the second half prices -z, using
    independent slopes. Otherwise a single adjoint encloses both endpoints.
    """
    seed = root.order[1]
    x = root.boxes[seed]
    n = len(row)
    a = x.lb.new_zeros(n, steps[0].shape[0], 1, 1)
    a.scatter_(1, channel[:, None, None, None], 1.)
    if alpha is not None:
        if n % 2:
            raise ValueError("expected paired cell objectives")
        a[n // 2:].neg_()
    pending = {steps[0].lid: a}
    lo, hi, error = (a.new_zeros(n) for _ in range(3))
    grids = {}
    one_hot = True
    dims = (1, 2, 3)
    magnitude = lo.clone()
    terms = x.lb.numel()
    for patch in steps:
        lid = patch.lid
        key = patch.shape[1:], patch.step, patch.side, patch.origin
        if key not in grids:
            grids[key] = _Grid(patch, row, col)
        grid = grids[key]
        a = pending.pop(lid) * grid.valid
        if a.shape[1:] != (patch.shape[0], patch.side, patch.side):
            raise ValueError("unexpected local adjoint shape")
        if lid == seed:
            l, u = grid.gather(x.lb), grid.gather(x.ub)
            pos, neg = a.clamp_min(0.), a.clamp_max(0.)
            lo += (pos * l + neg * u).sum(dims)
            if alpha is None:
                hi += (pos * u + neg * l).sum(dims)
            if scales is not None:
                terms = a[0].numel()
            magnitude = (a.abs() * torch.maximum(l.abs(), u.abs())).sum(dims)
            break

        # Preserve each caller's original reduction and underflow guard.
        # A layer maximum dominates every gathered coordinate, even at edges.
        if scales is None:
            error += (a.abs() * grid.gather(root._scales[lid])).sum(dims) + root._floors[lid]
        else:
            error += a.abs().sum(dims) * scales[lid] + root._floors[lid]
        layer = root.net.by_id[lid]
        p = layer.params
        if layer.kind == K.CONV2D:
            if p.get("bias") is not None:
                bias = a.sum((2, 3)) @ p["bias"].flatten()
                lo += bias
                if alpha is None:
                    hi += bias
            if not patch.parents:
                continue
            if one_hot and scales is not None and lid == steps[0].lid:
                out = p["weight"].index_select(0, channel)
                if alpha is not None:
                    out[n // 2:].neg_()
            elif one_hot:
                # Elementwise scale and bias before this first adjoint do
                # not mix channels. Read one filter per requested cell.
                factor = a.gather(1, channel[:, None, None, None])
                out = p["weight"].index_select(0, channel) * factor
            else:
                out = root._conv_adjoint(layer, a)
        elif layer.kind == K.AVGPOOL2D:
            out = a.repeat_interleave(2, 2).repeat_interleave(2, 3) * .25
        elif layer.kind == K.RELU:
            rho = grid.gather(root._residuals[lid])
            lo += (a.clamp_max(0.) * rho).sum(dims)
            slope = grid.gather(root._slopes[lid])
            if alpha is None:
                hi += (a.clamp_min(0.) * rho).sum(dims)
            else:
                if lid not in alpha:
                    alpha[lid] = slope.detach().clone().requires_grad_(True)
                slope = torch.where((a >= 0.) & (rho > 0.), alpha[lid], slope)
            out = a * slope
        elif layer.kind == K.SCALE:
            out = a * grid.gather(p["a"])
        elif layer.kind in (K.BIAS, K.ADD):
            # BIAS and ADD both propagate the coefficient unchanged.
            c = p["c"] if layer.kind == K.BIAS else p.get("bias")
            if c is not None:
                bias = (a * grid.gather(c)).sum(dims)
                lo += bias
                if alpha is None:
                    hi += bias
            out = a
        else:
            raise ValueError("unsupported spatial adjoint")
        if layer.kind in (K.CONV2D, K.ADD, K.AVGPOOL2D):
            one_hot = False
        for pred in patch.parents:
            pending[pred] = join_patches(pending[pred], out) if pred in pending else out
    if pending:
        raise ValueError("incomplete local support")
    error += _allowance(magnitude, terms + len(root.order))
    if alpha is not None:
        return _lower_trial(lo, error)
    return _outward(lo, hi, error)


@torch.no_grad()
def refine_local(root, parent, ids, deadline) -> Bounds | None:
    """Enclose selected cells in flattened order, or defer to full replay."""
    check_deadline(deadline)
    x = root.boxes[root.order[1]].lb
    if (ids.ndim != 1 or ids.dtype != torch.long or ids.device != x.device
            or x.dtype != torch.float64):
        raise ValueError("invalid local support query")
    steps = _plan(root, parent)
    if steps is None or not len(ids):
        return None
    chunk = patch_batch(steps)
    pieces = []
    for part in ids.split(chunk):
        check_deadline(deadline)
        # Keep the temporary scatter in range until the combined validity
        # check below. Never return bounds on a substituted index.
        coords = cell_coordinates(part.clamp(0, prod(steps[0].shape) - 1), steps[0].shape)
        pieces.append(patch_support(root, steps, *coords))
    lo, hi = (torch.cat([getattr(b, field) for b in pieces]) for field in ("lb", "ub"))
    valid = ((ids >= 0) & (ids < prod(steps[0].shape)) & lo.isfinite() & hi.isfinite() & (lo <= hi))
    if not bool(valid.all()):
        raise ValueError("invalid local support result")
    check_deadline(deadline)
    return Bounds(lo, hi)
