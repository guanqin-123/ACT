"""Certify dense ReLU classifiers by recomputing intermediate bounds per phase.

The first layer may be represented by opposite ReLUs. For an exact pair,
ReLU(z) - ReLU(-z) = z. The original two biases of the surrounding Gemms
remain part of the graph. Their sum can differ from any unsplit model.
The optimizer only proposes dual multipliers. Every bound used for pruning
is recomputed by an independent interval pass, including all hidden layers.
"""
from __future__ import annotations

import logging
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball, binary32_dot_error as _gemm_error, cat

log = logging.getLogger(__name__)


def _check_time(deadline):
    if not monotonic() < deadline:
        raise TimeoutError("incomplete ReLU phase cover")


class _NotPaired(ValueError):
    """The original affine/ReLU prefix must be retained."""


def _pair_indices(weight, bias, mix):
    """Select the positive rows only after checking the entire signed map."""
    positive, negative = mix == 1., mix == -1.
    if not bool(((positive.sum(1) == 1) & (negative.sum(1) == 1)
                 & ((mix == 0.) | positive | negative).all(1)).all()):
        raise _NotPaired("expected one signed ReLU pair per output")
    a, b = positive.long().argmax(1), negative.long().argmax(1)
    if not torch.equal(weight[a], -weight[b]) or not torch.equal(bias[a], -bias[b]):
        raise _NotPaired("non-opposite ReLU pair")
    return a


def _normalize(box, layers, paired=True):
    """Express the input as center + diagonal(radius) times a unit box."""
    (weight, bias), (mix, shift) = layers[:2]
    if not paired:
        w = Ball(weight)
        error = _gemm_error(w.abs() @ box.abs() + bias.abs(), weight.shape[1])
        return w * box.rad, w @ box.mid + Ball(bias, error.hi)
    a = _pair_indices(weight, bias, mix)
    w = Ball(weight[a])
    pre = w @ box.mid + bias[a]
    coeff = w * box.rad
    mag = w.abs() @ box.abs() + bias[a].abs()
    pair_error = _gemm_error(mag, weight.shape[1])
    # Monotonicity encloses ReLU(z+d1)-ReLU(-z+d2) in [z-r,z+r]
    # when both |di| <= r. There are only two nonzero products in mix.
    magnitude = pre.abs() + coeff.abs().sum(1) + 2. * pair_error + shift.abs()
    error = pair_error + _gemm_error(magnitude, 2)
    offset = pre + shift + Ball(torch.zeros_like(shift), error.hi)
    return coeff, offset


def _relaxations(boxes):
    """Use an endpoint majorant for any rounded or chosen secant slope."""
    result = []
    for lo, hi in boxes:
        if not bool((lo.isfinite() & hi.isfinite() & (lo <= hi)).all()):
            raise ValueError("invalid preactivation interval")
        l, u = lo.clamp_max(0.), hi.clamp_min(0.)
        crossing = (l < 0.) & (u > 0.)
        slope = torch.where(crossing, u / (u-l), (u > 0.).double()).clamp(0., 1.)
        chord = Ball(slope)
        excess = torch.maximum((chord * -l).hi, ((1.-chord) * u).hi)
        gap = torch.where(crossing, excess.clamp_min(0.), 0.)
        result.append((slope[:, None], gap[:, None], crossing[:, None]))
    return result


def _multipliers(layers, targets, phases, relaxations, steps, deadline):
    """Choose a lower slope per target and nonnegative duals for split signs.

    These iterations do not assert any bounds. We can keep different iterates
    for different rows since their dual problems are independent.
    """
    rows = targets[0].shape[0]
    if steps <= 1:
        # The first evaluation precedes every Adam update. With no later
        # iterate the proposals are exactly the initial binary32 chords and
        # zero phase prices. Broadcast them, then use the ordinary FP64 replay.
        _check_time(deadline)
        initial = tuple(s.float().double().expand(-1, rows, -1) for s, _, _ in relaxations)
        return initial, torch.zeros_like(phases[:, None], dtype=torch.float64).expand(-1, rows, -1)
    slopes = torch.cat([s for s, _, _ in relaxations], -1).float()
    widths = [s.shape[-1] for s, _, _ in relaxations]
    relu = [(s.float(), g.float(), mask) for s, g, mask in relaxations]
    weights = [(w.mid.float(), b.mid.float(), b.rad.float()) for w, b in layers]
    w, bias = targets
    base = w.mid.float().expand(len(phases), -1, -1)
    value = bias.lo.float().unsqueeze(0)
    signs = phases.float()[:, None]
    alpha = slopes.expand(-1, rows, -1).clone().requires_grad_()
    beta = torch.zeros_like(base[..., :1]).expand(-1, -1, phases.shape[1]).clone().requires_grad_()
    opt = torch.optim.Adam([alpha, beta], lr=.21)
    best = torch.full_like(base[..., 0], -torch.inf)
    saved = alpha.detach(), beta.detach()
    for step in range(steps):
        _check_time(deadline)
        coeff, offset = base, value
        parts = alpha.split(widths, -1)
        for i in reversed(range(len(weights))):
            slope, gap, crossing = relu[i]
            offset = offset + (coeff.clamp_max(0.) * gap).sum(-1)
            coeff = coeff*slope + coeff.relu()*(parts[i]-slope)*crossing
            if i == 0:
                coeff = coeff - beta * signs
            kernel, center, radius = weights[i]
            offset = offset + (coeff*center - coeff.abs()*radius).sum(-1)
            coeff = coeff @ kernel
        bound = offset - coeff.abs().sum(-1)
        better = (bound.detach() > best).unsqueeze(-1)
        saved = (torch.where(better, alpha.detach(), saved[0]),
                 torch.where(better, beta.detach(), saved[1]))
        best = torch.maximum(bound.detach(), best)
        if step == steps-1:
            break
        opt.zero_grad(set_to_none=True)
        (-bound.sum()).backward()
        opt.param_groups[0]["lr"] = .023 if step >= .8*steps else .076 if step >= .5*steps else .21
        opt.step()
        with torch.no_grad():
            alpha.clamp_(0., 1.)
            beta.clamp_min_(0.)
    return saved[0].double().clamp(0.,1.).split(widths, -1), saved[1].double().clamp_min(0.)


def _replay(layers, targets, phases, relaxations, alpha, beta):
    """Apply lower affine supports with outward rounding, accepting strict bounds only."""
    coeff, offset = targets
    for i in reversed(range(len(layers))):
        slope, gap, crossing = relaxations[i]
        lower = torch.where(crossing, alpha[i].clamp(0., 1.), slope)
        negative = coeff.clamp_max(0.)
        offset = offset + (negative * gap).sum(-1)
        coeff = negative * slope + coeff.clamp_min(0.) * lower
        if i == 0:
            # Every represented input obeys phase_i * z_i >= 0.
            coeff = coeff - Ball(beta.clamp_min(0.)) * phases[:, None]
        w, b = layers[i]
        offset = offset + (coeff * b).sum(-1)
        coeff = coeff @ w
    return (offset - coeff.abs().sum(-1)).lo


def _certify(layers, targets, boxes, phases, steps, deadline):
    relaxations = _relaxations(boxes)
    with torch.enable_grad():
        alpha, beta = _multipliers(layers, targets, phases, relaxations, steps, deadline)
    _check_time(deadline)
    result = _replay(layers, targets, phases, relaxations, alpha, beta)
    # The centered triangle may lose a tighter joint interval when it
    # expands an affine row through the preceding layer. Direct evaluation
    # on the final hidden box provides a second valid lower bound.
    lo, hi = boxes[-1]
    interval = Ball.endpoints(lo.clamp_min(0.), hi.clamp_min(0.))
    result = torch.maximum(result, (interval @ targets[0].T + targets[1]).lo)
    if not bool(result.isfinite().all()):
        raise ValueError("invalid dual bound")
    return result


def _hidden_bounds(layers, target, boxes, phases, steps, deadline):
    w, b = target
    targets = cat([w, -w]), cat([b, -b])
    low, neg_high = _certify(layers, targets, boxes, phases, steps, deadline).chunk(2, 1)
    return low, -neg_high


def _intersect(lo, hi, lower, upper):
    if any(t.shape != lo.shape or t.dtype != lo.dtype or t.device != lo.device
           for t in (lower, upper)):
        raise ValueError("unexpected hidden bound format")
    if not bool((lower.isfinite() & upper.isfinite()).all()):
        raise ValueError("nonfinite hidden enclosure")
    lo, hi = torch.maximum(lo, lower), torch.minimum(hi, upper)
    if not bool((lo.isfinite() & hi.isfinite() & (lo <= hi)).all()):
        raise ValueError("inconsistent hidden enclosure")
    return lo, hi


def _prepare(box, original, paired):
    """Normalize the signed or ordinary prefix once for this input domain."""
    auto = paired is None
    if auto:
        # A width ratio is only a cheap filter for a possible cancellation.
        paired = len(original) >= 3 and len(original[0][1]) == 2 * len(original[1][1])
    try:
        first = _normalize(box, original, paired)
    except _NotPaired:
        if not auto:
            raise
        paired = False
        first = _normalize(box, original, paired)
    w, b = first
    radius = w.abs().sum(1)
    lo, hi = (b-radius).lo, (b+radius).hi
    return first, original[2 if paired else 1:], lo, hi


def _root(prepared, target, steps, deadline, *, second_bound=None, prefix_bound=None):
    """Intersect optional independent proofs for hidden affine maps.

    second_bound receives the normalized first and second maps including
    rounding errors, with retained first-layer bounds. prefix_bound starts
    at the third map and receives all preceding maps and their enclosures.
    Their outputs must enclose every preactivation over the entire box.
    """
    layer, remaining, lo, hi = prepared
    layers, boxes = [], []
    for i, (weight, bias) in enumerate(remaining):
        # A dead ReLU is exactly zero. Removing its column preserves both
        # the affine map and the original reduction length used in the guard.
        live = hi > 0.
        if not bool(live.any()):
            raise ValueError("no live hidden units")
        layers.append((layer[0][live], layer[1][live]))
        boxes.append((lo[None,live], hi[None,live]))
        w = Ball(weight[:,live])
        error = _gemm_error(w.abs() @ hi[live] + bias.abs(), weight.shape[1])
        b = Ball(bias, error.hi)
        if i == len(remaining)-1:
            keep = torch.arange(len(bias), device=bias.device) != target
            margin = w[target] - w[keep], b[target] - b[keep]
            return layers, boxes, margin
        layer = w, b
        phases = torch.zeros_like(boxes[0][0])
        low, high = _hidden_bounds(layers, layer, boxes, phases, steps, deadline)
        lo, hi = low[0], high[0]
        if i == 0 and second_bound is not None:
            left, right = boxes[0]
            lo, hi = _intersect(lo, hi, *second_bound(layers[0], layer, left[0], right[0], deadline))
        if i >= 1 and prefix_bound is not None:
            proof = prefix_bound(tuple(layers), tuple(boxes), layer, lo, hi, deadline)
            lo, hi = _intersect(lo, hi, *proof)
    raise ValueError("empty network")


def _children(layers, boxes, margin, signs, steps, deadline):
    lo, hi = boxes[0]
    local = [(torch.where(signs > 0., 0., lo), torch.where(signs < 0., 0., hi))]
    for i in range(1, len(layers)):
        lower, upper = _hidden_bounds(layers[:i], layers[i], local, signs, steps, deadline)
        lo, hi = boxes[i]
        local.append((torch.maximum(lo, lower), torch.minimum(hi, upper)))
    return _certify(layers, margin, local, signs, steps, deadline).amin(1)


@torch.no_grad()
def prove_margin(box, original, target, deadline, *, steps=20, batch=8, max_depth=11,
                 paired=True, second_bound=None, prefix_bound=None, fixed_screen=False):
    """Cover both closed phases for every selected ambiguous first-layer neuron.

    Set paired=None to detect a signed prefix, True to require one or False
    to preserve every layer for the supplied intermediate bound callbacks.
    A fixed screen may close the complete property before joint tightening.
    """
    _check_time(deadline)
    prepared = _prepare(box, original, paired)
    if fixed_screen and steps > 1:
        # The retained neurons can differ after tightening. Only share the
        # original normalized map and its unconditional first-layer interval.
        layers, boxes, margin = _root(prepared, target, 1, deadline)
        root = _certify(layers, margin, boxes, torch.zeros_like(boxes[0][0]), 1, deadline)
        log.info("[split-cover] fixed=%g", float(root.min()))
        if bool((root > 0.).all()):
            return monotonic() < deadline
        del layers, boxes, margin
        _check_time(deadline)
    layers, boxes, margin = _root(prepared, target, steps, deadline,
                                  second_bound=second_bound, prefix_bound=prefix_bound)
    lo, hi = boxes[0]
    signs = torch.zeros_like(lo)
    root = _certify(layers, margin, boxes, signs, steps, deadline)
    log.info("[split-cover] root=%g hidden widths=%s", float(root.min()),
             [len(bias) for _, bias in layers])
    if bool((root > 0.).all()):
        return monotonic() < deadline
    order = torch.where((lo[0] < 0.) & (hi[0] > 0.))[0]
    score = -lo[0, order] * hi[0, order] / (hi[0, order] - lo[0, order])
    order = order[score.argsort(descending=True)][:max_depth]
    visited, minimum = 0, float("inf")
    for depth, index in enumerate(order, start=1):
        signs = signs.repeat(2, 1)
        signs[:len(signs)//2, index] = 1.
        signs[len(signs)//2:, index] = -1.
        if depth < min(4, len(order)):
            continue
        bounds = torch.cat([_children(layers, boxes, margin, part, steps, deadline)
                            for part in signs.split(batch)])
        visited += len(signs)
        closed = bounds > 0.
        if bool(closed.any()):
            minimum = min(minimum, float(bounds[closed].min()))
        signs = signs[~closed]
        log.info("[split-cover] depth=%d examined=%d remaining=%d min_closed=%g",
                 depth, visited, len(signs), minimum)
        if not len(signs):
            return monotonic() < deadline
    return False
