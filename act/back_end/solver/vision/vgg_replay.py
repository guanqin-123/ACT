"""Directed root bounds for sparse perturbations on the checked VGG graph.

Convolution centers use a fixed-point leading product. Keeping its roundoff
separate from that of the small residuals prevents absolute-value propagation
from amplifying an ordinary dot product's error across all thirteen layers.
The last two dense layers are composed before taking absolute values.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from act.back_end.interval_arithmetic import Ball, _next, _out, relu_envelope


VGG_LAYER_COUNT = 16
MAX_INPUT_SYMBOLS = 128
_MAX_SYMBOLS = 288
_SYMBOL_CHUNK = 8
_SYMBOL_BYTES = 3 << 30
_OUTLIER_RATIO = 96


class SparseCapacityError(ValueError):
    """The full input box exceeds the sparse replay's symbol budget."""


def checked_box(net, lo, hi):
    """Both VGG proofs require the complete image and binary64 parameters."""
    if (lo.dtype != torch.float64 or hi.dtype != torch.float64
            or lo.shape != net.input_shape or hi.shape != lo.shape
            or len(net.layers) != VGG_LAYER_COUNT
            or any(t.dtype != torch.float64 for layer in net.layers for t in (layer.weight, layer.bias))
            or not bool((lo.isfinite() & hi.isfinite() & (lo <= hi)).all())):
        raise ValueError("expected a checked double VGG model and finite ordered endpoints")
    return Ball.endpoints(lo, hi)


def _leading(x, bits):
    """Round to one common binary lattice. The remainder is exact by Sterbenz."""
    peak = float(x.abs().amax())
    if not math.isfinite(peak) or peak > 2.**100:
        raise ArithmeticError("nonfinite or excessive convolution operand")
    exponent = max(-100, math.frexp(peak)[1])
    step = math.ldexp(1., exponent - bits)
    return torch.round(x / step) * step


def _conv(x, weight):
    # Explicit im2col rules out transformed kernels such as Winograd and FFT.
    columns = F.unfold(x, 3, padding=1)
    y = weight.flatten(1) @ columns
    return y.reshape(len(x), len(weight), *x.shape[-2:])


def _two_sum(x, y):
    """Knuth TwoSum for binary64 round-to-nearest with gradual underflow."""
    total = x + y
    part = total - x
    return total, (x - (total - part)) + (y - part)


def _center(x, layer, *, separate_correction=False):
    w, b = layer.weight, layer.bias[None, :, None, None]
    n = w[0].numel()
    # n * (2**bits)**2 <= 2**52. Every partial sum is exact in binary64,
    # for any order of accumulation, including fused multiply-add.
    bits = (52 - (n - 1).bit_length()) // 2
    a, h = _leading(x, bits), _leading(w, bits)
    dx, dw = x - a, w - h
    leading, d1 = _two_sum(_conv(a, h), b)
    rest = _conv(dx, h) + _conv(x, dw)
    center, d2 = _two_sum(leading, rest)
    magnitude = _conv(dx.abs(), h.abs()) + _conv(x.abs(), dw.abs())
    # The exact two addition residuals are deterministic. A single shared
    # symbol at +1 represents their sum, with its rounding still in the box.
    correction = d1 + d2
    err = correction.abs() * 1.12e-16 + magnitude * ((n + 2) * 5.e-16)
    if not separate_correction:
        return center, _out(err + correction.abs(), n + 4)
    return center, _out(err, n + 4), correction



def _magnitude(symbols):
    return _out(symbols.abs().sum(0, keepdim=True), len(symbols))


def _promote(symbols, error):
    """Move isolated large box radii into independent signed symbols.

    A ReLU crossing or a changed pool winner can dominate the tiny rounding
    radii nearby. Keeping its sign shared across subsequent convolutions
    avoids repeatedly propagating that one term through absolute weights.
    The selection is heuristic. Each chosen radius moves intact to its own
    row and all other radii stay in the box, including when the budget fills.
    """
    capacity = _SYMBOL_BYTES // (error.numel() * error.element_size())
    room = min(_MAX_SYMBOLS, capacity) - len(symbols)
    if room <= 0:
        return symbols, error
    flat = error.flatten()
    # A few dominant crossings can raise the mean far above a smaller
    # crossing. Compare against the largest radius just outside the budget
    # as well. Unselected entries keep their full original radii.
    values, indices = flat.topk(min(flat.numel(), room + 1))
    cutoff = torch.minimum(_OUTLIER_RATIO * flat.mean(), 8. * values[-1]).clamp_min(1.e-21)
    ids = indices[:room][values[:room] > cutoff]
    if not len(ids):
        return symbols, error
    out = symbols.new_zeros((len(symbols) + len(ids), *symbols.shape[1:]))
    out[:len(symbols)].copy_(symbols)
    extra = out[len(symbols):].flatten(1)
    extra[torch.arange(len(ids), device=error.device), ids] = flat[ids]
    return out, flat.index_fill(0, ids, 0.).reshape_as(error)


def _pool(center, symbols, error):
    best, indices = F.max_pool2d(center, 2, return_indices=True)

    def winner(x):
        idx = indices.flatten(2).expand(len(x), -1, -1)
        return x.flatten(2).gather(2, idx).reshape(len(x), *best.shape[1:])

    selected = winner(symbols)
    # Max >= winner. An upper bound follows by comparing each losing
    # interval against the winning affine form with its smallest noise.
    upper = _next(center + _out(_magnitude(symbols) + error), 1)
    upper.flatten(2).scatter_(2, indices.flatten(2), -torch.inf)
    other = F.max_pool2d(upper, 2)
    excess = _next(_next(other - best, 1) + _magnitude(selected), 1)
    return best, selected, torch.maximum(winner(error), excess)


def _convolve_symbols(symbols, w):
    """Evaluate only occupied 3x3 windows on the large sparse feature maps.

    A discarded window is identically zero in all channels. The other
    windows use the ordinary FP64 dot product and the same error allowance
    as the dense path. Chunking bounds the temporary patch matrix.
    """
    batch, _, height, width = symbols.shape
    result = symbols.new_empty((batch, len(w), height, width))
    for start in range(0, batch, _SYMBOL_CHUNK):
        chunk = symbols[start:start + _SYMBOL_CHUNK]
        target = result[start:start + len(chunk)]
        if min(height, width) < 28:
            target.copy_(_conv(chunk, w))
            continue
        present = (chunk != 0.).any(1)
        occupied = F.max_pool2d(present.float(), 3, stride=1, padding=1) != 0.
        b, i, j = torch.where(occupied)
        if len(i) * 4 >= occupied.numel():
            target.copy_(_conv(chunk, w))
            continue
        target.zero_()
        if len(i):
            windows = F.pad(chunk, (1, 1, 1, 1)).unfold(2, 3, 1).unfold(3, 3, 1)
            patches = windows.permute(0, 2, 3, 1, 4, 5)[b, i, j].flatten(1)
            target.permute(0, 2, 3, 1)[b, i, j] = patches @ w.flatten(1).T
    return result


def _step(center, symbols, error, layer):
    w = layer.weight
    n = w[0].numel()
    c, rounding, correction = _center(center, layer, separate_correction=True)
    g = _convolve_symbols(symbols, w)
    # The total symbol rounding error is charged once to the box remainder.
    allowance = _out(error + _magnitude(symbols) * (5.e-16 * (n + 2)))
    e = _out(rounding + _conv(allowance, w.abs()), n + 4)
    if len(g) < _MAX_SYMBOLS and (len(g) + 1) * c.numel() * c.element_size() <= _SYMBOL_BYTES:
        if bool(correction.any()):
            g = torch.cat((g, correction))
    else:
        e = _out(e + correction.abs())
    radius = _magnitude(g)
    if not (c.isfinite() & radius.isfinite() & e.isfinite()).all():
        raise ArithmeticError("nonfinite preactivation")
    # ReLU is 1-Lipschitz, so the remainder e survives unchanged.
    # If the affine part alone crosses zero, absorb its possible overshoot.
    crossing = _next(radius - c.abs(), 1).clamp_min(0.)
    e = torch.where(c <= -_out(e + radius), 0., _out(e + crossing))
    g.mul_(c > 0)
    c = c.relu()
    return _pool(c, g, e) if layer.pool else (c, g, e)


def _linear_error(matrix, radius):
    return (matrix.abs() @ radius).hi


def _tail(x, layers, label, rivals, deadline, symbols=None, *, input_support=None):
    """Carry signed symbols to the margin, charging the residual box separately."""

    one, two, out = layers
    w1, w2 = one.weight, two.weight
    if input_support is None:
        def input_support(matrix):
            return _linear_error(matrix, x.rad)
        z1 = Ball(w1) @ x + one.bias
    else:
        z1 = Ball(w1) @ x.mid + one.bias
        z1 = Ball(z1.mid, _out(z1.rad + input_support(Ball(w1))))
    if symbols is not None:
        g1 = Ball(w1) @ symbols.T
        z1 = Ball(z1.mid, _out(z1.rad + g1.abs().sum(1).hi))
    s1, residual1 = relu_envelope(z1)
    mid1 = (Ball(w1) @ x.mid + one.bias) * s1 + residual1.mid
    mid2 = Ball(w2) @ mid1 + two.bias
    err2 = _linear_error(Ball(w2), residual1.rad)
    # Zero slopes remove the linear part only. Their ReLU remainder is
    # already charged above, and remains in the final objective below.
    active = torch.where(s1 != 0.)[0]
    selected = w1.index_select(0, active)
    slopes = s1.index_select(0, active)
    for j in range(0, len(w2) if len(active) else 0, 256):
        if time.monotonic() >= deadline:
            raise TimeoutError("dense replay exceeded deadline")
        rows = slice(j, j + 256)
        matrix = (Ball(w2[rows].index_select(1, active)) * slopes) @ selected
        err2[rows] = _next(err2[rows] + input_support(matrix), 1)
    if symbols is not None:
        g2 = (Ball(w2) * s1) @ g1
        err2 = _out(err2 + g2.abs().sum(1).hi)
    s2, residual2 = relu_envelope(Ball(mid2.mid, _out(mid2.rad + err2)))
    diff = Ball(out.weight[label]) - out.weight[rivals]
    bias = Ball(out.bias[label]) - out.bias[rivals]
    margin = diff @ (mid2 * s2 + residual2.mid) + bias
    back1 = (diff * s2) @ w2
    back0 = (back1 * s1) @ w1
    uncertainty = (Ball(_linear_error(diff, residual2.rad))
                   + _linear_error(back1, residual1.rad) + input_support(back0))
    if symbols is not None:
        # Each column is one shared input or nonlinear remainder. Its
        # contributions may cancel before taking the absolute value.
        uncertainty = uncertainty + ((diff * s2) @ g2).abs().sum(1).hi
    return (margin - uncertainty).lo


@torch.no_grad()
def replay(net, lo, hi, label, rivals, deadline, *, fixed_radii=None):
    box = checked_box(net, lo, hi)
    if fixed_radii is not None:
        # The reader prices both exact decimal literals of round-trip
        # singletons relative to the stored binary midpoint.
        if (fixed_radii.shape != lo.shape or fixed_radii.dtype != torch.float64
                or not bool(((fixed_radii >= 0.) & (fixed_radii.isfinite() | (lo != hi))).all())):
            raise ValueError("invalid fixed pixel radii")
        box = Ball(box.mid, torch.where(lo == hi, fixed_radii, box.rad))
    # Tiny intervals stay in the remainder. The choice only affects precision.
    ids = torch.nonzero(box.rad.flatten() > 1.e-12).flatten()
    if len(ids) > MAX_INPUT_SYMBOLS:
        raise SparseCapacityError("sparse replay capacity exceeded")
    g = lo.new_zeros((max(1, len(ids)), *lo.shape[1:]))
    g.flatten(1)[torch.arange(len(ids), device=lo.device), ids] = box.rad.flatten()[ids]
    e = box.rad.clone()
    e.flatten()[ids] = 0.
    c = box.mid
    convs = net.layers[:-3]
    for i, layer in enumerate(convs):
        if time.monotonic() >= deadline:
            raise TimeoutError("convolution replay exceeded deadline")
        c, g, e = _step(c, g, e, layer)
        if i + 1 < len(convs):
            g, e = _promote(g, e)
    tail = Ball(c.flatten(), e.flatten())
    return _tail(tail, net.layers[-3:], label, rivals, deadline, g.flatten(1))
