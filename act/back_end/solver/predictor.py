"""Input partition proof for controller minus linear predictor objectives.

Each hidden affine form retains one coefficient per input coordinate. Independent
remainder intervals cover discarded ReLU errors. A separate backward pass scores
each signed output and bounds its full residual against the linear predictor.
"""
import logging
import time

import torch

from act.back_end.interval_arithmetic import Ball, cat, relu_envelope

log = logging.getLogger(__name__)
# Single-pass outward padding. Each dot product has <=256 terms, so 1e-11
# exceeds 100 times gamma(512) in float64. The additive floor dominates
# subnormal truncation. The multiplier applies to absolute contributions
# before cancellation, including bias, rather than to a final small result.
_PAD = 1e-11


def _upper(net, lo, hi, thresholds):
    weights, bias, absolute, head, skip = net
    batch = len(lo)
    center = (lo + hi) * .5
    radius = (hi - lo) * .5 + _PAD * (1 + center.abs())
    forms = torch.cat((center[:, None], torch.diag_embed(radius)), dim=1)
    error = _PAD * (1 + center.abs())
    hidden = []
    for w, b, aw in zip(weights[:-1], bias[:-1], absolute[:-1]):
        scale = (forms.abs().sum(1) + error) @ aw + b.abs()
        padding = _PAD * (scale + 1)
        forms = forms @ w
        forms[:, 0] += b
        error = error @ aw + padding
        gradients = forms[:, 1:].abs()
        spread = gradients.sum(1) + error + padding
        l = forms[:, 0] - spread - padding
        u = forms[:, 0] + spread + padding
        # Any stored slope in [0,1] is a valid lower line. Recompute the
        # upper intercept at both endpoints for this rounded slope.
        pos, neg = u.clamp_min(0.), l.clamp_max(0.)
        slope = (pos / (pos - neg + 1e-100)).clamp(0., 1.)
        gap = torch.maximum(l.clamp_min(0.) - slope * l, pos - slope * u).clamp_min(0.) + padding
        hidden.append((slope, gap, l, u, gradients))
        forms = forms * slope[:, None]
        forms[:, 0] += gap * .5
        error = error * slope + gap * .5 + padding

    a = head.expand(batch, -1, -1)
    d = -thresholds.expand(batch, -1)
    sensitivity = lo.new_zeros((batch, len(head), lo.shape[1]))
    for i in reversed(range(len(weights))):
        prev = hidden[i - 1][3].clamp_min(0.) if i else torch.maximum(lo.abs(), hi.abs())
        # Charge the error in A @ W against the preceding activation
        # enclosure. No sign assumptions on either A or the weights.
        scale = prev @ absolute[i] + bias[i].abs()
        pad = _PAD * (1 + d.abs() + (a.abs() * scale[:, None]).sum(-1))
        d = d + a @ bias[i] + pad
        a = a @ weights[i].T
        if i:
            slope, gap, l, u, gradients = hidden[i - 1]
            # A heuristic for reduction in ReLU relaxation uncertainty.
            # It only chooses a split and never eliminates a box.
            sensitivity += (a.abs() * (slope * (1 - slope))[:, None]) @ gradients.transpose(1, 2)
            line = torch.where(a >= 0, slope[:, None], (u > -l)[:, None])
            magnitude = torch.maximum(l.abs(), u.abs()) + gap
            pad = _PAD * (1 + d.abs() + (a.abs() * magnitude[:, None]).sum(-1))
            d = d + (a.clamp_min(0.) * gap[:, None]).sum(-1) + pad
            a = a * line

    magnitude = (a.abs() + skip.abs()) * (1 + center.abs() + radius)[:, None]
    pad = _PAD * (1 + d.abs() + magnitude.sum(-1))
    a = a + skip
    width = a.abs() * radius[:, None]
    d = d + (a * center[:, None] + width).sum(-1) + pad
    upper, worst = d.max(dim=1)
    scores = width + 8 * sensitivity
    dim = scores.gather(1, worst[:, None, None].expand(-1, 1, lo.shape[1])).squeeze(1).argmax(1)
    return upper, dim


@torch.no_grad()
def cover_predictor(net, lo, hi, limits, deadline):
    """Check every closed subbox. Splitting heuristics have no proof role."""
    if not time.monotonic() < deadline:
        return False
    thresholds = net[3].new_tensor(limits)
    boxes = thresholds.new_tensor([[lo, hi]])
    # Each pending hidden layer retains a dense input Jacobian. Keep their
    # combined working set bounded even for long, wide controller chains.
    inputs = boxes.shape[-1]
    symbols = (inputs + 1) * (inputs + sum(w.shape[1] for w in (net[0] or ())))
    batch = min(4096 if boxes.is_cuda else 512, max(1, (128 << 20) // (8 * symbols)))
    return _cover(boxes, lambda l, h: _upper(net, l, h, thresholds), deadline, batch=batch)


def _cover(boxes, support, deadline, *, batch):
    dims = torch.arange(boxes.shape[-1], device=boxes.device)
    visited = 0
    # Accumulated children coexist with their concatenation. Refuse a wave
    # that cannot retain its entire cover within the frontier budget.
    max_frontier = (256 << 20) // (2 * len(dims) * boxes.element_size())
    for depth in range(64):
        children = []
        next_count = 0
        for block in boxes.split(batch):
            visited += len(block)
            if visited > 2_000_000 or time.monotonic() >= deadline:
                return False
            l, u = block.unbind(dim=1)
            bound, split = support(l, u)
            unresolved = ~(torch.isfinite(bound) & (bound < 0))
            pending = block[unresolved]
            if len(pending):
                next_count += 2 * len(pending)
                if next_count > max_frontier:
                    return False
                left, right = pending.unbind(dim=1)
                midpoint = (left + right) * .5
                selected = split[unresolved, None] == dims[None, :]
                children.extend((torch.stack((left, torch.where(selected, midpoint, right)), 1),
                                 torch.stack((torch.where(selected, midpoint, left), right), 1)))
        if not children:
            log.info("Controller proof closed %d boxes at depth %d", visited, depth)
            return time.monotonic() < deadline
        boxes = torch.cat(children)
    return False


def _affine(z, w, b):
    return z[0] @ w + b, z[1] @ w


def _range(z):
    center, gradient = z
    radius = gradient.abs().sum(1).hi
    return center + Ball(torch.zeros_like(radius), radius)


def _apply(z, slope, error):
    return z[0] * slope + error, z[1] * slope[:, None]


def _clip(z, cap):
    """Enclose clip(t) - slope*t by evaluating all interior breakpoints."""
    box = _range(z)
    lo, hi = box.lo, box.hi
    a = torch.maximum(torch.minimum(lo, cap), -cap)
    b = torch.maximum(torch.minimum(hi, cap), -cap)
    delta = hi - lo
    slope = torch.where(delta > 0., (b-a) / delta, 0.).clamp(0., 1.)
    left = Ball(a) - Ball(lo) * slope
    right = Ball(b) - Ball(hi) * slope
    lower, upper = torch.minimum(left.lo, right.lo), torch.maximum(left.hi, right.hi)
    for knot in (-cap, cap):
        inside = (lo <= knot) & (knot <= hi)
        residual = Ball(knot) * (1. - Ball(slope))
        lower = torch.where(inside, torch.minimum(lower, residual.lo), lower)
        upper = torch.where(inside, torch.maximum(upper, residual.hi), upper)
    return _apply(z, slope, Ball.endpoints(lower, upper))


def _invariant_bounds(w, b, lo, hi):
    box = Ball.endpoints(lo, hi)
    x = Ball(box.mid), Ball(torch.diag_embed(box.rad))
    action = _clip(_affine(x, w[5], b[5]), b[6])
    control = _affine(action, w[10], b[10])
    free = _affine(x, w[4], b[4])
    y = _clip((control[0] + free[0], control[1] + free[1]), b[11])
    z = cat([x[0], y[0]]), cat([x[1], y[1]])
    for i in (0, 1, 2):
        z = _affine(z, w[i], b[i])
        if i != 2:
            z = _apply(z, *relu_envelope(_range(z)))

    # A violation needs -V(x) >= 0 and V(y) >= 0. Any nonnegative
    # normalized combination with strict negative support excludes it.
    n = len(lo)
    c0, c1 = -z[0][:n], z[0][n:]
    a0, a1 = -z[1][:n, :, 0], z[1][n:, :, 0]
    da = a1.mid - a0.mid
    trial = torch.where(da != 0., a1.mid / da, 0.).clamp(0., 1.)
    weights = torch.cat((trial, torch.zeros_like(c0.mid), torch.ones_like(c0.mid)), dim=1)
    p = Ball(weights)
    q = 1. - p
    center = p * c0 + q * c1
    gradient = p[:, :, None] * a0[:, None] + q[:, :, None] * a1[:, None]
    bound = (center + gradient.abs().sum(2)).hi.amin(1)
    split = (a0.mid.abs() + a1.mid.abs() + .1 * (hi - lo)).argmax(1)
    return bound, split


@torch.no_grad()
def cover_invariant(w, b, lo, hi, deadline):
    """Reject simultaneous V(x) <= 0 and V(next(x)) >= 0 over the entire box."""
    boxes = w[0].new_tensor([[lo, hi]])
    return _cover(boxes, lambda l, h: _invariant_bounds(w, b, l, h), deadline,
                  batch=8192 if boxes.is_cuda else 2048)
