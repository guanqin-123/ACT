"""Certified input cover for a single hidden layer and a scalar output margin."""
import logging
import math
import time

import torch

from act.back_end.interval_arithmetic import Ball, cat

log = logging.getLogger(__name__)


def _minorant(box, w, b, v, bias, keep, other):
    """On normalized inputs t in [-1,1], return L(t) = affine(t) - sum |hinge(t)|.

    Replace positive multiples of ReLU by a supporting line through the origin.
    Negative multiples use ReLU(z) = (z + |z|)/2 exactly. The result is concave,
    so the minimum over the full continuous input box occurs at a vertex.
    """
    center = Ball(box.mid) @ w + b
    coeff = Ball(box.rad[:, None]) * w
    weight = Ball(v[:, keep]) - v[:, other]
    negative = v[:, keep] < v[:, other]
    slope = torch.where(negative, .5, (center.mid > 0).double())
    signed = weight * slope
    intercept = (center * signed).sum() + (Ball(bias[keep]) - bias[other])
    linear = cat(((coeff * signed).sum(1, True), coeff[:, negative] * signed[negative]), 1)
    constant = cat((intercept.reshape(1), center[negative] * signed[negative]), 0)
    return constant.reshape(1, -1), linear


def _roundoff(box, w, b, v, bias):
    """Charge both binary32 affine maps in addition to real interval replay.

    Each dot plus bias has at most 2*n+1 rounding steps. For n <= 2048,
    (2*n+2)*2^-23 dominates gamma_(2*n+1) in round-to-nearest arithmetic.
    ReLU is nonexpansive. The absolute allowance covers gradual underflow.
    """
    if max(len(w), len(v)) > 2048:
        raise ValueError("unsupported reduction size")
    magnitude = Ball(box.abs().hi) @ w.abs() + b.abs()
    hidden_error = magnitude * ((2*len(w)+2)*2.**-23) + 1.e-30
    final = (magnitude + hidden_error) @ v.abs() + bias.abs()
    if not (torch.isfinite(magnitude.hi).all() and torch.isfinite(final.hi).all()
            and (magnitude.hi <= 1.e30).all() and (final.hi <= 1.e30).all()):
        return math.inf
    output_error = hidden_error @ v.abs() + final * ((2*len(v)+2)*2.**-23) + 1.e-30
    return float(output_error.sum().hi)


def _face_lower(offset, remaining):
    if not len(remaining):
        return (offset[:, 0] - offset[:, 1:].abs().sum(1)).lo
    if offset.shape[1] == 1:
        return (offset[:, 0] - remaining[:, 0].abs().sum()).lo
    # For any chosen slope s, |c+d| - s*d is convex in d. Bound its
    # maximum by the two endpoints, retaining correlation in the linear part.
    center = offset[:, 1:]
    radius = remaining[:, 1:].abs().sum(0).hi
    slope = (center.mid / radius.clamp_min(1e-100)).clamp(-1., 1.)
    shift = Ball(slope) * radius
    intercept = torch.maximum(((center - radius).abs() + shift).hi,
                              ((center + radius).abs() - shift).hi)
    linear = remaining[:, 0] - Ball(slope) @ remaining[:, 1:].T
    return (offset[:, 0] - Ball(intercept).sum(1) - linear.abs().sum(1)).lo


@torch.no_grad()
def certify_margin(box, layers, keep, other, deadline, *, max_faces=32768):
    """Close both signs of every unresolved coordinate or return incomplete."""
    if time.monotonic() >= deadline:
        return False
    guard = _roundoff(box, *layers)
    if not math.isfinite(guard):
        return False
    offset, coeff = _minorant(box, *layers, keep, other)
    coeff = coeff[coeff.mid.abs().sum(1).argsort(descending=True)]
    width = len(coeff)
    covered = nodes = 0
    minimum = float('inf')
    for depth in range(width+1):
        if time.monotonic() >= deadline or len(offset) > max_faces:
            return False
        lower = _face_lower(offset, coeff[depth:])
        if not torch.isfinite(lower).all():
            return False
        nodes += len(offset)
        closed = lower > guard
        count = int(closed.sum())
        if count:
            covered += count << (width-depth)
            minimum = min(minimum, float(lower[closed].min()))
        if count == len(offset):
            log.info("[hinge-cover] faces=%d depth=%d vertices=%d/%d lower=%.12g guard=%.12g",
                     nodes, depth, covered, 1 << width, minimum, guard)
            return covered == 1 << width and time.monotonic() < deadline
        if depth == width:
            return False
        live = offset[~closed]
        offset = cat((live - coeff[depth], live + coeff[depth]), 0)
    return False
