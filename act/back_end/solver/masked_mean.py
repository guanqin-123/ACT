"""Affine propagation for masked mean pooling and scalar predictions.

Retain independent symbols for up to three wide coordinates in each input box.
Every other coordinate and each relaxation remainder is a closed interval.
This keeps the cost linear in the number of rows even for very wide towers.
"""
from __future__ import annotations

from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball, _out, cat, reduction_error, relu_envelope


_SYMBOLS = 3
# A dense coefficient buffer is only one of several live temporaries. Limit
# each such FP64 buffer independently of the number of unresolved children.
_BUFFER_BYTES = 96 * 2**20


def _hull(form: Ball) -> Ball:
    """Column zero is constant. Each other column multiplies its own [-1,1] symbol."""
    uncertainty = form[:, 1:].abs().sum(1).hi
    return Ball(form.mid[:, 0], _out(form.rad[:, 0] + uncertainty))


def _dense(form, layer, rectify=True):
    weight, magnitude, bias = layer
    # Exact binary coefficients. Bound both the mid dot product and the
    # rounding of the nonnegative product used to enclose its radius.
    n = weight.shape[0]
    mid = form.mid @ weight
    spread = form.rad + reduction_error(form.mid.abs(), n)
    affine = Ball(mid, _out(spread @ magnitude, n + 1))
    form = cat((affine[:, :1] + bias, affine[:, 1:]), dim=1)
    if not rectify:
        return form
    slope, remainder = relu_envelope(_hull(form))
    linear = form * slope[:, None]
    return cat((linear[:, :1] + remainder[:, None], linear[:, 1:]), dim=1)


def dense_parameters(weight, bias):
    if (weight.ndim != 2 or bias.shape != (weight.shape[1],)
            or weight.dtype != torch.float64 or bias.dtype != torch.float64
            or not bool(weight.isfinite().all() & bias.isfinite().all())):
        raise ValueError("expected finite FP64 dense coefficients")
    return weight, weight.abs(), bias


def _symbolic(box):
    flat = box.rad.flatten(1)
    k = min(_SYMBOLS, flat.shape[1])
    widths, indices = flat.topk(k, dim=1, sorted=False)
    # A spare symbol has an exactly zero coefficient. Only the selected
    # coordinates leave the remainder, including when several widths tie.
    spread = flat.scatter(1, indices, 0.).reshape(box.shape)
    slopes = flat.new_zeros((len(box), k, flat.shape[1]))
    slopes.scatter_(2, indices.unsqueeze(-1), widths.unsqueeze(-1))
    slopes = slopes.reshape(len(box), k, *box.shape[1:])
    return cat((Ball(box.mid, spread)[:, None], Ball(slopes)), dim=1)


def _pool(form, mask, first, second):
    """An exact binary mask is structural. Zero entries need no dense evaluation."""
    counts = mask.sum(1)
    if not bool(((mask == 0) | (mask == 1)).all() & (counts > 0).all()):
        raise ValueError("expected a nonempty binary mask")
    batch, terms, rows, width = form.shape
    ids = torch.where(mask.flatten() == 1)[0]
    active = form.transpose(1, 2).reshape(batch * rows, terms, width)[ids]
    result = _dense(_dense(active, first), second)
    if ids.numel() == batch:
        return result
    def restore(t):
        full = t.new_zeros((batch * rows, terms, t.shape[-1]))
        full.index_copy_(0, ids, t)
        return full.reshape(batch, rows, terms, -1)
    return Ball(restore(result.mid), restore(result.rad)).sum(1) / counts[:, None, None]


def _score(box, groups, layers):
    columns = []
    form = _symbolic(box)
    for rows, width, first, second in groups:
        mask = box.mid[:, rows, width]
        if bool((box.rad[:, rows, width] != 0).any()):
            raise ValueError("uncertain pooling mask")
        columns.append(_pool(form[:, :, rows, :width], mask, first, second))
    z = _hull(_dense(_dense(cat(columns, dim=-1), layers[0]), layers[1], False))
    # Sigmoid is increasing. Apply the enclosed exponential separately to
    # the endpoints, avoiding a potentially zero interval denominator.
    def sigmoid(x):
        return (1. + Ball(-x).exp()).reciprocal()
    return Ball.endpoints(sigmoid(z.lo).lo, sigmoid(z.hi).hi)


def predict(lo, hi, groups, layers, copies):
    if (lo.ndim != 3 or lo.shape != hi.shape or lo.dtype != torch.float64
            or hi.dtype != torch.float64 or copies not in (1, 2) or lo.shape[1] % copies
            or not bool((lo.isfinite() & hi.isfinite() & (lo <= hi)).all())):
        raise ValueError("unsupported masked-mean input")
    rows = lo.shape[1] // copies
    box = Ball.endpoints(lo.reshape(-1, rows, lo.shape[2]), hi.reshape(-1, rows, hi.shape[2]))
    # Budget for every mask bit being set. The score of each copy is
    # independent, so chunks may cross a dual pair boundary before reshape.
    peak = max(len(range(*sl.indices(rows))) * max(first[0].shape[1], second[0].shape[1])
               for sl, _, first, second in groups)
    peak = max(peak, *layers[0][0].shape, *layers[1][0].shape)
    chunk = max(1, _BUFFER_BYTES // (lo.element_size() * (1 + _SYMBOLS) * peak))
    if len(box) <= chunk:
        scores = _score(box, groups, layers)
    else:
        scores = cat([_score(box[i:i + chunk], groups, layers) for i in range(0, len(box), chunk)])
    scores = scores.reshape(len(lo), copies)
    return scores[:, 0] if copies == 1 else scores[:, 0] - scores[:, 1]


@torch.no_grad()
def excludes(lo, hi, groups, layers, copies, lower, threshold, deadline, *, depth=40):
    """Exclude every unsafe half-space on its own input box and both closed children."""
    if (not len(lo) or lower.shape != (len(lo),) or threshold.shape != lower.shape
            or lower.dtype != torch.bool or threshold.dtype != torch.float64
            or not bool(threshold.isfinite().all())):
        return False
    for stage in range(depth + 1):
        if monotonic() >= deadline or len(lo) > 1024:
            return False
        result = predict(lo, hi, groups, layers, copies)
        l, u = result.lo, result.hi
        if not bool((l.isfinite() & u.isfinite() & (l <= u)).all()):
            return False
        keep = torch.where(lower, l <= threshold, u >= threshold)
        if not bool(keep.any()):
            return monotonic() < deadline
        if stage == depth:
            return False
        a, b = lo[keep].flatten(1), hi[keep].flatten(1)
        index = (b - a).argmax(dim=1, keepdim=True)
        mid = ((a + b) * .5).gather(1, index)
        if not bool(((mid > a.gather(1, index)) & (mid < b.gather(1, index))).all()):
            return False
        lo = torch.cat((a, a.scatter(1, index, mid))).view(-1, *lo.shape[1:])
        hi = torch.cat((b.scatter(1, index, mid), b)).view(-1, *hi.shape[1:])
        lower, threshold = lower[keep].repeat(2), threshold[keep].repeat(2)
    return False
