"""Exclude a conjunction of score comparisons over a complete dense-network box.

A different comparison may be false on each leaf. The forward affine pass
retains generator correlations for preactivation enclosures. The backward
pass uses a one-sided ReLU support for a selected score difference.
"""
from __future__ import annotations

import logging
import math
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball, _next
from act.back_end.solver.paired_zonotope import _inflate, _PAD, _TINY, _split_axis, _split_weights

log = logging.getLogger(__name__)


def _affine(parameters, lower, upper):
    """Propagate c + G ξ ± error with independently bounded generators.

    DenseNetwork.validate limits the affine form to 306 rows and the
    contraction width to 50, as required by the paired zonotope guards.
    """
    mean, layers = parameters
    if (lower.ndim != 2 or lower.shape != upper.shape or lower.shape[1] != len(mean)
            or lower.dtype != torch.float64 or upper.dtype != torch.float64):
        raise ValueError("expected one binary64 interval per input coordinate")
    center = (lower + upper)*.5
    radius = _next(torch.maximum(center-lower, upper-center), 1)
    source = center - mean
    error = _PAD*(center.abs() + mean.abs()) + _TINY
    inputs = Ball(source, _inflate(radius + error))
    form = torch.cat((source[:, None], torch.diag_embed(radius)), dim=1)
    regions = []
    valid = (lower <= upper).all()
    for layer, (w, b, aw) in enumerate(layers[:-1]):
        # A dot product and bias addition use at most 101 operations.
        magnitude = form.abs().sum(1) @ aw + b.abs()
        error = _inflate(error @ aw + _PAD*magnitude)
        form = form @ w
        form[:, 0] += b
        mid = form[:, 0]
        size = _inflate(form[:, 1:].abs().sum(1) + error)
        lo, hi = _next(mid-size, -1), _next(mid+size, 1)
        valid &= (lo.isfinite() & hi.isfinite() & (lo <= hi)).all()
        crossing = (lo < 0.) & (hi > 0.)
        slope = torch.where(crossing, hi / (hi-lo), (lo >= 0.).double()).clamp_(0., 1.)
        # For each binary64 slope upper-bound the secant's intercept
        # at both endpoints. ReLU - slope*z lies in [0,2*h].
        h = torch.where(crossing, _inflate(.5*torch.maximum(-slope*lo, (1.-slope)*hi)), 0.)
        sensitivity = form[:, 1:1 + len(mean)].abs() * (slope*(1.-slope))[:, None]
        regions.append((lo, hi, slope, h, sensitivity))
        if layer == len(layers)-2:
            # Used only to rank the competitors. No certification decision
            # uses this heuristic center.
            estimate = mid.relu() @ layers[-1][0] + layers[-1][1]
            break
        error = _inflate(error * slope + _PAD*(mid.abs() + size + h))
        form *= slope[:, None]
        mid += h
        slots = crossing.cumsum(1)
        n = int(slots[:, -1].max())
        if n:
            extra = form.new_zeros((len(form), n, w.shape[1]))
            extra.scatter_(1, (slots-1).clamp_min_(0)[:, None], h[:, None])
            form = torch.cat((form, extra), dim=1)
    if not regions:
        # Direct affine output. As above, this estimate only ranks comparisons.
        estimate = source @ layers[-1][0] + layers[-1][1]
    if not bool(valid):
        raise ArithmeticError("nonfinite preactivation bound")
    return inputs, estimate, regions


def _upper(parameters, lower, upper, comparisons):
    inputs, estimate, regions = _affine(parameters, lower, upper)
    _, layers = parameters
    # If even one necessary condition Y_a >= Y_b is false everywhere
    # in a box, the whole conjunction is impossible in that box.
    first, second = comparisons.T
    selected = (estimate[:, first] - estimate[:, second]).argmin(1)
    left, right = first[selected], second[selected]
    w, b, _ = layers[-1]
    coeff = Ball(w.T[left]) - w.T[right]
    offset = Ball(b[left]) - b[right]
    bound = lower.new_full((len(lower),), torch.inf)
    scores = torch.zeros_like(lower)
    for i in reversed(range(len(regions))):
        lo, hi, slope, h, sensitivity = regions[i]
        endpoint = Ball.endpoints(lo.relu(), hi.relu())
        bound = torch.minimum(bound, (offset + (coeff * endpoint).sum(1)).hi)
        # With sparse terminal activations, the zero lower support is
        # often tighter than an inclined one. Both are globally valid.
        lower_slope = (lo >= 0.).double() if i >= len(regions)-2 else slope
        positive = coeff.clamp_min(0.)
        offset = offset + (positive * (2.*h)).sum(1)
        scale = coeff.mid.abs() * (2. if i < len(regions)-2 else .5)
        scores += (sensitivity * scale[:, None]).sum(2)
        coeff = positive * slope + coeff.clamp_max(0.) * lower_slope
        w, b, _ = layers[i]
        offset = offset + (coeff * b).sum(1)
        coeff = coeff @ w.T
    bound = torch.minimum(bound, (offset + (coeff * inputs).sum(1)).hi)
    scores += .12 * (upper-lower) * coeff.mid.abs()
    if not bool(bound.isfinite().all()):
        raise ArithmeticError("nonfinite advisory comparison")
    return bound, scores


@torch.inference_mode()
def certify_advisory(network, lower, upper, comparisons, device, deadline, *, batch=None):
    """Check an exhaustive partition, including the common split endpoints."""
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float64, device=device)

    if not monotonic() < deadline:
        return False
    network.validate()
    if (len(lower) != network.inputs or len(upper) != network.inputs
            or not all(math.isfinite(l) and math.isfinite(h) and l <= h
                       for l, h in zip(lower, upper, strict=True))):
        return False
    if (not comparisons or any(
            len(pair) != 2 or any(type(i) is not int or not 0 <= i < network.outputs for i in pair)
            for pair in comparisons)):
        return False
    pairs = torch.tensor(comparisons, dtype=torch.long, device=device)
    lo, hi = tensor(lower).unsqueeze(0), tensor(upper).unsqueeze(0)
    weights = _split_weights(lo)
    layers = [(tensor(w), tensor(b), tensor(w).abs()) for w,b in network.layers]
    parameters = tensor(network.mean), layers
    if batch is None:
        batch = 4096 if lo.is_cuda else 256
    nodes = leaves = covered = 0
    worst = -float("inf")
    for depth in range(60):
        if not monotonic() < deadline:
            return False
        covered *= 2
        bounds, scores = [], []
        for left, right in zip(lo.split(batch), hi.split(batch), strict=True):
            if not monotonic() < deadline:
                return False
            value, sensitivity = _upper(parameters, left, right, pairs)
            bounds.append(value)
            scores.append(sensitivity)
        bound = torch.cat(bounds)
        keep = bound >= 0.
        closed = int((~keep).sum())
        nodes += len(lo)
        leaves += closed
        covered += closed
        if closed:
            worst = max(worst, float(bound.masked_fill(keep,-torch.inf).max()))
        if depth % 5 == 0 or closed == len(lo):
            log.info("[advisory] depth=%d nodes=%d open=%d leaves=%d max_closed=%.9g",
                     depth, nodes, len(lo)-closed, leaves, worst)
        if closed == len(lo):
            return (covered == 1 << depth and nodes == 2*leaves-1 and worst < 0.
                    and monotonic() < deadline)
        if len(lo)-closed > 750000:
            return False
        lo, hi = lo[keep], hi[keep]
        axis = _split_axis(lo, hi, torch.cat(scores)[keep], weights)
        a, b = lo.gather(1,axis), hi.gather(1,axis)
        mid = (a+b)*.5
        if not bool(((a < mid) & (mid < b)).all()):
            return False
        lo = torch.cat((lo, lo.scatter(1, axis, mid)))
        hi = torch.cat((hi.scatter(1, axis, mid), hi))
    return False
