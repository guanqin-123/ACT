"""Simultaneous real-arithmetic upper bounds on dense networks' differences.

Initial generator rows use shared input symbols. ReLU remainders
are independent between neurons and between the two networks. Each accepted
leaf excludes both directions of the difference for all declared outputs.
"""
from __future__ import annotations

import logging
import time
from fractions import Fraction

import torch

from act.back_end.interval_arithmetic import _next
from act.front_end.vnnlib_loader.paired import DenseNetwork, PairedQuery

log = logging.getLogger(__name__)

# As in interval_arithmetic, use IEEE binary64 sums of products (FMA allowed).
# There are <=306 rows, <=50 terms per dot product and <1024 elementary
# operations on any path of one local error estimate. gamma_1024 < 2^-42.
# Leave a factor of 64 including the rounding of the estimate itself.
_PAD = 2.**-36
_TINY = 2.**-700


def _inflate(nonnegative):
    return (1. + _PAD)*nonnegative + _TINY


def _parameters(networks, device):
    if len(networks) not in (1, 2):
        raise ValueError("expected a single network or a pair")
    for net in networks:
        net.validate()
        if net.widths != networks[0].widths:
            raise ValueError("incompatible dense shapes")

    def stack(arrays):
        return torch.stack([torch.as_tensor(a, dtype=torch.float64, device=device) for a in arrays])

    mean = stack(net.mean for net in networks).unsqueeze(1)
    layers = []
    for pair in zip(*(net.layers for net in networks), strict=True):
        w = stack(weight for weight, _ in pair)
        b = stack(bias for _, bias in pair).unsqueeze(1)
        layers.append((w, b, w.abs(), b.abs()))
    return mean, layers


def _upper_bounds(parameters, lo, hi, *, split_scores=None, coordinate=None):
    """Enclose the output difference and optionally accumulate split priorities.

    The caller supplies zeroed scratch space for the heuristic. Its values
    never enter a bound or a decision to close a box.
    """
    mean, layers = parameters
    if (lo.ndim != 2 or hi.shape != lo.shape or mean.shape[-1] != lo.shape[1]
            or lo.dtype != torch.float64 or hi.dtype != torch.float64):
        raise ValueError("expected one binary64 interval per input coordinate")
    center = (hi + lo)*.5
    radius = _next(torch.maximum(center-lo, hi-center), 1)
    batch, inputs = lo.shape
    shared_rows = inputs + 1  # affine center and all input generators
    count = len(mean)
    q = lo.new_zeros((count, batch, shared_rows, inputs))
    q[:, :, 0] = center - mean
    q[:, :, 1:] = torch.diag_embed(radius)
    error = _PAD*(center.abs()+mean.abs()) + _TINY
    valid = (hi >= lo).all(dim=1)
    for index, (w, bias, aw, ab) in enumerate(layers):
        # q = [c ; G] gives c+G^T eta, |eta| <= 1. Sum of absolute
        # dot-product errors <= gamma_101*((|c|+sum|G|)@|W| + |b|).
        scale = torch.bmm(q.abs().sum(2), aw) + ab
        error = _inflate(torch.bmm(error, aw) + _PAD*scale)
        q = torch.bmm(q.flatten(1, 2), w).view(count, batch, -1, w.shape[2])
        q[:, :, 0] += bias
        if index + 1 == len(layers):
            break
        magnitudes = q[:, :, 1:].abs()
        rad = _inflate(magnitudes.sum(2) + error)
        mid = q[:, :, 0]
        lower = _next(mid-rad, -1)
        upper = _next(mid+rad, 1)
        valid &= (lower.isfinite() & upper.isfinite() & (lower <= upper)).all(dim=(0, 2))
        unstable = (lower < 0) & (upper > 0)
        # Any slope s in [0,1] works. For an unstable ReLU its residual
        # lies in [0, max(-s*lower, (1-s)*upper)], enclosed by h+h*eta_new.
        slope = torch.where(unstable, upper/torch.where(unstable, upper-lower, 1.),
                            (lower >= 0).double()).clamp_(0., 1.)
        if split_scores is not None:
            # Only the original input generators correspond to splittable axes.
            # Their coefficients already include the box radii. Weight both
            # networks' contributions by the ReLU ambiguity, zero for stable
            # units and largest for intervals symmetric about the kink.
            ambiguity = (slope * (1. - slope)).unsqueeze(2)
            split_scores.add_((magnitudes[:, :, :inputs] * ambiguity).sum((0, 3)))
        del magnitudes
        h = torch.where(unstable, _inflate(.5*torch.maximum(-slope*lower, (1-slope)*upper)), 0.)
        error = _inflate(slope*error + _PAD*(mid.abs() + rad + h))
        q *= slope.unsqueeze(2)
        mid += h
        # Compact independently per box and network. Each uncertain unit
        # gets its own new symbol and every stable unit writes zero.
        slots = unstable.cumsum(2)
        size = int(slots[:, :, -1].max())
        if size:
            extra = q.new_zeros((count, batch, size, w.shape[2]))
            extra.scatter_(2, (slots-1).clamp_min_(0).unsqueeze(2), h.unsqueeze(2))
            q = torch.cat((q, extra), dim=2)
    if coordinate is not None:
        # An upper cap on a single output only needs its own affine hull.
        # Round the signed final sum up, including near cancellation.
        if count != 1 or not 0 <= coordinate < q.size(-1):
            raise ValueError("expected a single-network output coordinate")
        z = q[0, :, :, coordinate]
        radius = _inflate(z[:, 1:].abs().sum(1) + error[0, :, coordinate])
        upper = _next(z[:, 0] + radius, 1)
        if not bool((valid & upper.isfinite() & (radius >= 0)).all()):
            raise ArithmeticError("invalid scalar enclosure")
        return upper
    if count != 2:
        raise ValueError("a difference requires two networks")
    shared = (q[0, :, :shared_rows] - q[1, :, :shared_rows]).abs().sum(1)
    independent = q[:, :, shared_rows:].abs().sum((0, 2)) + error.sum(0)
    result = _inflate(shared + independent).amax(1)
    if not bool((valid & result.isfinite() & (result >= 0)).all()):
        raise ArithmeticError("invalid paired enclosure")
    return result


def _split_weights(lo):
    """Keep the historical five-coordinate split order, otherwise prefer width."""
    if lo.shape[-1] == 5:
        return lo.new_tensor([.5, 1., 1., .3, .3])
    return lo.new_ones((lo.shape[-1],))


def _split_axis(lo, hi, scores, weights):
    """Fall back to weighted width when the shared generators give no guidance."""
    center = (lo + hi) * .5
    interior = (lo < center) & (center < hi)
    scores = scores.masked_fill(~interior, 0.)
    largest = scores.amax(1, keepdim=True)
    fallback = ((hi - lo) * weights).masked_fill(~interior, 0.)
    priority = torch.where(largest.isfinite() & (largest > 0), scores, fallback)
    return priority.argmax(1, keepdim=True)


@torch.inference_mode()
def paired_candidate(networks, query, device, deadline):
    """Follow promising open boxes for a witness. Never certify from this subset.

    This uses a separate frontier from certify_pair. Pruned or deprioritized
    boxes here have no effect on its complete binary cover. The selected input
    still needs both original models and every property assertion replayed.
    """
    if time.monotonic() >= deadline:
        return None
    if len(networks) != 2:
        raise ValueError("expected two dense networks")
    parameters = _parameters(networks, device)
    query.check_network(networks[0])
    mean, layers = parameters
    lo = torch.tensor([query.lower], device=device, dtype=torch.float64)
    hi = torch.tensor([query.upper], device=device, dtype=torch.float64)
    weights = _split_weights(lo)
    width = 512 if lo.is_cuda else 64
    for depth in range(48):
        if time.monotonic() >= deadline:
            return None
        scores = torch.zeros_like(lo)
        bound = _upper_bounds(parameters, lo, hi, split_scores=scores)
        open_boxes = (bound > query.threshold).nonzero().flatten()
        if not len(open_boxes):
            return None
        lo, hi, scores = lo[open_boxes], hi[open_boxes], scores[open_boxes]
        # Evaluate actual midpoints. The center of a relaxed output zonotope
        # need not be attained at the input midpoint or at any feasible input.
        center = (lo + hi) * .5
        value = center - mean
        for index, (w, bias, _, _) in enumerate(layers):
            value = torch.bmm(value, w) + bias
            if index + 1 < len(layers):
                value.relu_()
        delta = (value[0] - value[1]).abs().amax(1)
        best, order = delta.topk(min(len(delta), width))
        if float(best[0]) > query.threshold and time.monotonic() < deadline:
            log.info("[paired-root] proposed input depth=%d delta=%.10g", depth, best[0])
            return center[order[0]].clone()
        lo, hi = lo[order], hi[order]
        axis = _split_axis(lo, hi, scores[order], weights)
        mid = center[order].gather(1, axis)
        lo = torch.cat((lo, lo.scatter(1, axis, mid)))
        hi = torch.cat((hi.scatter(1, axis, mid), hi))
    return None


@torch.inference_mode()
def certify_pair(networks: tuple[DenseNetwork, DenseNetwork], query: PairedQuery,
                 device, deadline: float) -> bool:
    """Cover the closed input box by bisection. An incomplete tree proves nothing."""
    return _cover(networks, query, device, deadline)


def certify_coordinate(network, query, coordinate, device, deadline):
    """Prove a one-sided cap using the same complete closed-box partition."""
    return _cover((network,), query, device, deadline, coordinate=coordinate)


@torch.inference_mode()
def _cover(networks, query, device, deadline, *, coordinate=None):
    started = time.monotonic()
    if not started < deadline:
        return False
    parameters = _parameters(networks, device)
    query.check_network(networks[0])
    lo = torch.tensor([query.lower], device=device, dtype=torch.float64)
    hi = torch.tensor([query.upper], device=device, dtype=torch.float64)
    # Split order is heuristic. Every selected coordinate produces both
    # closed halves with a common binary64 endpoint.
    weights = _split_weights(lo)
    batch_size = 1024 if lo.is_cuda else 128
    nodes = leaves = 0
    volume = Fraction(0)
    worst = -float("inf")
    for depth in range(60):
        bounds = []
        split_scores = torch.zeros_like(lo)
        for j in range(0, len(lo), batch_size):
            if not time.monotonic() < deadline:
                return False
            batch = slice(j, j + batch_size)
            bounds.append(_upper_bounds(parameters, lo[batch], hi[batch],
                                        split_scores=split_scores[batch], coordinate=coordinate))
        bound = torch.cat(bounds)
        keep = bound > query.threshold
        live = int(keep.sum())
        closed = len(lo) - live
        if closed:
            worst = max(worst, float(bound.masked_fill(keep, -torch.inf).max()))
        nodes += len(lo)
        leaves += closed
        volume += Fraction(closed, 1 << depth)
        if not live:
            complete = volume == 1 and nodes == 2*leaves-1 and worst <= query.threshold
            if coordinate is not None:
                log.info("[coordinate-root] nodes=%d leaves=%d depth=%d coverage=%s output=%d "
                         "upper=%.17g threshold=%.17g", nodes, leaves, depth, volume,
                         coordinate, worst, query.threshold)
                return complete and time.monotonic() < deadline
            log.info("[paired-root] nodes=%d leaves=%d depth=%d coverage=%s directions=%d "
                     "max_abs_delta_ub=%.17g threshold=%.17g elapsed_s=%.4f",
                     nodes, leaves, depth, volume, 2 * networks[0].outputs, worst,
                     query.threshold, time.monotonic()-started)
            return complete and time.monotonic() < deadline
        if live > 500000:
            return False
        lo, hi = lo[keep], hi[keep]
        axis = _split_axis(lo, hi, split_scores[keep], weights)
        a, b = lo.gather(1, axis), hi.gather(1, axis)
        mid = (a+b)*.5
        if not bool(((a < mid) & (mid < b)).all()):
            return False
        lo = torch.cat((lo, lo.scatter(1, axis, mid)))
        hi = torch.cat((hi.scatter(1, axis, mid), hi))
    return False
