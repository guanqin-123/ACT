"""Batched affine enclosures for disjunctions of boxes over dense ReLU networks.

Enclose the real model and ordinary binary32 sums of products. Each box
keeps its own input symbols throughout all layers. ReLU remainder intervals
are independent. They cannot be dropped when the same input is reused.
"""
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball, binary32_dot_error, relu_envelope


def _hull(center, generators):
    radius = generators.abs().sum(1).hi
    return center + Ball(torch.zeros_like(radius), radius)


def _dot_radius(previous, weight, bias):
    """Bound binary32 rounding for any addition tree, with or without FMA.

    Let S be the sum of absolute terms including bias, T their signed sum.
    Any exact partial sum has magnitude at most M=(S+|T|)/2, the larger of
    the positive and negative masses. This includes each individual term.

    With u=2^-24 and an absolute underflow allowance h=2^-124 per operation,
    n separately rounded products contribute at most 2uM+n*h. If E bounds
    accumulated errors, each addition contributes at most u*(M+E)+h.
    A fused product needs no separate product error. After <=n additions
    E <= (1+u)^n * ((n+2)*u*M+2*n*h). For n<=4096 this is enclosed by
    binary32_dot_error(M,n). Keep its full-width factor and the original
    overflow check on S. Either enclosure is valid independently.
    """
    width = weight.shape[1]
    magnitude = previous.abs() @ weight.T.abs() + bias.abs()
    ordinary = binary32_dot_error(magnitude, width)
    partial = (magnitude + (previous @ weight.T + bias).abs()) * .5
    return torch.minimum(ordinary.hi, binary32_dot_error(partial, width).hi)


def affine_enclosure(layers, lo, hi, deadline):
    """Return a simultaneous output interval for every complete input box."""
    return _forward(layers, lo, hi, deadline, records=None)


@torch.no_grad()
def _forward(layers, lo, hi, deadline, records):
    if (not layers or lo.ndim != 2 or lo.shape != hi.shape or not lo.numel()
            or lo.dtype != torch.float64 or hi.dtype != torch.float64
            or not bool((lo.isfinite() & hi.isfinite() & (lo <= hi)).all())):
        raise ValueError("invalid dense box batch")
    box = Ball.endpoints(lo, hi)
    center, generators = Ball(box.mid), Ball(torch.diag_embed(box.rad))
    previous = box
    valid = lo.new_ones((), dtype=torch.bool)
    for index, (weight, bias) in enumerate(layers):
        if not monotonic() < deadline:
            raise TimeoutError("dense propagation deadline")
        error = _dot_radius(previous, weight, bias)
        center = center @ weight.T + Ball(bias.expand_as(error), error)
        generators = generators @ weight.T
        hull = _hull(center, generators)
        lower, upper = hull.lo, hull.hi
        valid &= (lower.isfinite() & upper.isfinite() & (lower <= upper)).all()
        if index + 1 < len(layers):
            previous = hull.clamp_min(0.)
            slope, remainder = relu_envelope(hull)
            # Every real activation in the current box lies in
            # slope * z + remainder, including both endpoints of a crossing.
            center = center * slope + remainder
            generators = generators * slope[:, None]
            if records is not None:
                records.append((error, slope, remainder.hi))
        elif records is not None:
            records.append((error, None, None))
    if not bool(valid):
        raise ArithmeticError("nonfinite intermediate dense bounds")
    return lower, upper


@torch.no_grad()
def _support(layers, lo, hi, outputs, at_most, limits, deadline):
    """Replay a signed objective backward, charging each additive error once."""
    records = []
    # Retain the hidden-layer record only for inconclusive boxes.
    _forward(layers, lo, hi, deadline, records)
    sign = torch.where(at_most, 1., -1.).double()
    selector = lo.new_zeros(len(lo), len(layers[-1][1]))
    a = Ball(selector.scatter_(1, outputs[:, None], sign[:, None]))
    d = Ball(-sign * limits)
    for (weight, bias), (error, slope, gap) in zip(reversed(layers), reversed(records), strict=True):
        if not monotonic() < deadline:
            raise TimeoutError("dense replay deadline")
        if slope is not None:
            # For z' = slope*z + r, 0 <= r <= gap. Positive objective
            # coefficients take r=0, negative ones take r=gap. Interval
            # clipping encloses both choices if a coefficient straddles 0.
            d = d + (a.clamp_max(0.) * gap).sum(1)
            a = a * slope
        # Combine all paths to one neuron before charging its roundoff.
        d = d + (a * Ball(bias.expand_as(error), error)).sum(1)
        a = a @ weight
    box = Ball.endpoints(lo, hi)
    bound = (d + (a * box).sum(1)).lo
    return bound.isfinite() & (bound > 0.)


def excludes(layers, lo, hi, outputs, at_most, limits, deadline, *, depth=6, max_boxes=65536):
    """Exclude each unsafe y[j] <= t or y[j] >= t on its own closed box."""
    if (not layers or limits.dtype != torch.float64 or lo.ndim != 2 or len(lo) == 0 or hi.shape != lo.shape
            or any(v.shape != (len(lo),) for v in (outputs, at_most, limits))
            or at_most.dtype != torch.bool or outputs.dtype != torch.long
            or not bool(((outputs >= 0) & (outputs < len(layers[-1][1])) & limits.isfinite()).all())):
        raise ValueError("incomplete or inconsistent dense clauses")
    for level in range(depth + 1):
        if len(lo) > max_boxes or not monotonic() < deadline:
            return False
        low, high = affine_enclosure(layers, lo, hi, deadline)
        rows = torch.arange(len(lo), device=lo.device)
        closed = torch.where(at_most, low[rows, outputs] > limits, high[rows, outputs] < limits)
        if bool(closed.all()):
            return monotonic() < deadline
        live = ~closed
        closed[live] = _support(layers, lo[live], hi[live], outputs[live], at_most[live],
                                limits[live], deadline)
        if bool(closed.all()):
            return monotonic() < deadline
        if level == depth:
            break
        # Keep every unresolved clause on both children, including the split
        # point. Budget exhaustion never certifies a prefix of the cover.
        live = ~closed
        a, b = lo[live], hi[live]
        if len(a) * 2 > max_boxes:
            return False
        mid = a * .5 + b * .5
        axis = (b - a).argmax(1, keepdim=True)
        split = mid.gather(1, axis)
        if not bool(((a.gather(1, axis) < split) & (split < b.gather(1, axis))).all()):
            return False
        lo = torch.cat((a, a.scatter(1, axis, split)))
        hi = torch.cat((b.scatter(1, axis, split), b))
        outputs, at_most, limits = (v[live].repeat(2) for v in (outputs, at_most, limits))
    return False
