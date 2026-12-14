"""Closed-box verification with independent ReLU errors and shared input symbols.

Row zero carries the constant. Each other row multiplies a separate variable
in [-1,1]. A nonnegative tensor covers numerical error in the entire affine
form, so the spatial kernels only need to propagate signed FP64 coefficients.
"""
from dataclasses import dataclass
import logging
from math import isfinite
from time import monotonic

import torch

from act.back_end.replay_arithmetic import residual_upper
from act.back_end.dual_tf.affine_conv import prepare_conv
from act.back_end.interval_arithmetic import Ball, _next, _out, reduction_error

log = logging.getLogger(__name__)


def _channel(x, ndim):
    return x.reshape(-1, *([1] * (ndim - 1)))


def _normalization(params):
    gamma, beta, mean, var, epsilon = params
    a = Ball(gamma) / (Ball(var) + epsilon).sqrt()
    b = Ball(beta) - a * mean

    def apply(q, err):
        scale, offset, arad, brad = (_channel(v, err.ndim) for v in (a.mid, b.mid, a.rad, b.rad))
        mag = _out(q.abs().sum(0) + err, len(q))
        err = _out(scale.abs() * err + arad * mag + brad
                   + reduction_error(mag * scale.abs() + offset.abs(), 2))
        q = q * scale
        q[0].add_(offset)
        return q, err
    return apply


def _affine(kind, weight, bias, stride, pad):
    if kind == 'linear':
        w = weight.T.contiguous()
        wa = w.abs()
        def signed(x):
            return x @ w
        def absolute(x):
            return x @ wa
    else:
        signed = prepare_conv(kind, weight, stride, pad)
        absolute = prepare_conv(kind, weight.abs(), stride, pad)
    # Including all taps in a transposed filter is conservative for every
    # stride phase. Each output uses no more products than this count.
    n = weight.numel() // weight.shape[1 if kind == 'transpose' else 0]

    def apply(q, err):
        # Sum over symbols *before* applying |W|. By positivity this bounds
        # the dot-product errors for every joint choice of their signs.
        mag = _out(q.abs().sum(0), len(q))
        spread = _out(err + reduction_error(mag, n + 1))
        err = _out(absolute(spread[None])[0], n + 1)
        q = signed(q)
        if bias is not None:
            b = _channel(bias, err.ndim)
            err = _out(err + reduction_error(q[0].abs() + b.abs(), 1))
            q[0].add_(b)
        return q, err
    return apply


def prepare(ops):
    layers = []
    for kind, weight, bias, stride, pad in ops:
        if kind in ('relu', 'reshape'):
            layer = weight
        elif kind == 'bn':
            layer = _normalization(weight)
        elif kind in ('linear', 'conv', 'transpose'):
            layer = _affine(kind, weight, bias, stride, pad)
        else:
            raise ValueError('unsupported affine operator')
        layers.append((kind, layer))
    return layers


def _hull(q, err):
    return Ball(q[0], _out(q[1:].abs().sum(0) + err, len(q)))


def _relu(q, err, lo, hi, ids):
    slope = torch.where(lo >= 0., 1., torch.where(hi <= 0., 0., hi / (hi - lo))).clamp(0., 1.)
    # For the stored slope, 0 <= ReLU(x)-s*x <= 2*h on the full interval.
    # Use exact zero on stable units to avoid introducing redundant symbols.
    half = residual_upper(lo, hi, slope) * .5
    half = torch.nextafter(half, torch.full_like(half, torch.inf))
    h = torch.where((lo < 0.) & (hi > 0.), half, 0.)
    err = _out(slope * err + reduction_error(torch.maximum(lo.abs(), hi.abs()) + h, 2))
    # Allocate the new form only once, including its sparse noise rows.
    out = q.new_empty((len(q) + len(ids), *err.shape))
    torch.mul(q, slope, out=out[:len(q)])
    out[0].add_(h)
    if len(ids):
        extra = out[len(q):].flatten(1)
        extra.zero_()
        extra[torch.arange(len(ids), device=q.device), ids] = h.flatten()[ids]
    return out, err


@dataclass
class Bound:
    lower: float
    upper: float
    scores: torch.Tensor
    symbols: int
    inputs: torch.Tensor | None = None


def bound(layers, lo, hi, max_symbols=4096):
    """Enclose one box. A symbol limit only requests further subdivision."""
    d = len(lo)
    if max_symbols < d + 1:
        raise ValueError("symbol budget cannot represent the input box")
    box = Ball.endpoints(lo, hi)
    q = torch.cat((box.mid[None], torch.diag(box.rad)))
    err = torch.zeros_like(lo)
    scores = torch.zeros_like(lo)
    valid = torch.ones((), device=lo.device, dtype=torch.bool)
    for kind, op in layers:
        if kind == 'reshape':
            q, err = q.reshape(len(q), *op), err.reshape(*op)
        elif kind == 'relu':
            hull = _hull(q, err)
            l, u = hull.lo, hull.hi
            valid &= (l.isfinite() & u.isfinite() & (l <= u)).all()
            ids = torch.where(((l < 0.) & (u > 0.)).flatten())[0]
            if len(ids):
                # The heuristic does not enter the enclosure. Repeatedly
                # split inputs that move a large fraction of crossing units.
                impact = q[1:1+d].flatten(1).index_select(1, ids).abs().sum(1)
                scores += impact / impact.sum().clamp_min(1e-100)
            if len(q) + len(ids) > max_symbols:
                if not bool(valid):
                    raise ArithmeticError('nonfinite intermediate bounds')
                return Bound(-torch.inf, torch.inf, scores, len(q) + len(ids))
            q, err = _relu(q, err, l, u, ids)
        else:
            q, err = op(q, err)
    if err.numel() != 1 or not bool(valid):
        raise ArithmeticError('invalid intermediate bounds or nonscalar result')
    result = _hull(q, err)
    lower, upper = float(result.lo), float(result.hi)
    if not (isfinite(lower) and isfinite(upper) and lower <= upper):
        raise ArithmeticError('invalid scalar bounds')
    return Bound(lower, upper, scores, len(q), q[1:d+1].reshape(d).clone())


def _restrict(a, b, res, safe_lo, safe_hi):
    """Keep every input that can reach the one remaining unsafe tail.

    In a lower-tail query, moving a symbol away from its minimizing end
    increases the affine lower bound by |g_i| times that displacement.
    Every such increase is nonnegative. Thus each alone is at most the
    gap to the unsafe threshold. Negating the form handles the other tail.
    """
    if res.inputs is None or (res.lower <= safe_lo and res.upper >= safe_hi):
        return a, b
    if res.lower <= safe_lo:
        g, gap = res.inputs, safe_lo - res.lower
    else:
        g, gap = -res.inputs, res.upper - safe_hi
    if not isfinite(gap) or gap < 0.:
        return a, b
    gap = _next(g.new_full((), gap), 1)
    step = _next(gap / g.abs(), 1)
    cap = _next(step - 1., 1).clamp_max(1.)
    box = Ball.endpoints(a, b)
    offset = _next(cap * box.rad, 1)
    lo = torch.where(g < 0., torch.maximum(a, _next(box.mid - offset, -1)), a)
    hi = torch.where(g > 0., torch.minimum(b, _next(box.mid + offset, 1)), b)
    if not bool((lo <= hi).all()):
        raise ArithmeticError('invalid affine subdomain')
    return lo, hi


@torch.no_grad()
def excludes(ops, lo, hi, safe_lo, safe_hi, deadline, *, depth=48, max_symbols=4096):
    """The two unsafe tails are inclusive. Only strict separation closes a box."""
    if (lo.ndim != 1 or not len(lo) or lo.shape != hi.shape or lo.dtype != torch.float64
            or max_symbols < 1 + len(lo) or hi.dtype != torch.float64 or not safe_lo < safe_hi or monotonic() >= deadline
            or not bool((lo.isfinite() & hi.isfinite() & (lo <= hi)).all())):
        return False
    layers = prepare(ops)
    stack = [(lo, hi, 0)]
    seen = closed = narrowed = 0
    while stack and monotonic() < deadline:
        a, b, level = stack.pop()
        res = bound(layers, a, b, max_symbols)
        seen += 1
        if seen % 100 == 0:
            log.info("[affine-boxes] visited=%d closed=%d depth=%d symbols=%d", seen, closed, level, res.symbols)
        if res.lower > safe_lo and res.upper < safe_hi:
            closed += 1
            continue
        if level >= depth:
            return False
        aa, bb = _restrict(a, b, res, safe_lo, safe_hi)
        widths = b - a
        a, b = aa, bb
        if bool(((widths > 0.) & (b - a <= .5 * widths)).any()):
            stack.append((a, b, level+1))
            narrowed += 1
            continue
        mid = a * .5 + b * .5
        possible = (mid > a) & (mid < b)
        if not bool(possible.any()):
            return False
        scores = res.scores if bool((res.scores[possible] > 0.).any()) else b - a
        j = int(torch.where(possible, scores, -torch.inf).argmax())
        left, right = b.clone(), a.clone()
        left[j] = right[j] = mid[j]
        stack.extend(((right, b, level+1), (a, left, level+1)))
    log.info('[affine-boxes] visited=%d closed=%d restricted=%d pending=%d',
             seen, closed, narrowed, len(stack))
    return not stack and monotonic() < deadline
