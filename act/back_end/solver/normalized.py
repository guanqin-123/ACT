"""Affine propagation and interval replay for normalized nonnegative scores.

The leading two dimensions of each affine form are batch and coefficient.
Coefficient zero is the center. All coefficients are binary64 enclosures,
including approximation error from the ReLU relaxation.
"""
from __future__ import annotations

import torch

from act.back_end.interval_arithmetic import Ball, _out, cat, relu_envelope


def _hull(form):
    radius = form[:, 1:].abs().sum(1).hi
    return Ball(form.mid[:, 0], _out(form.rad[:, 0] + radius))


def _dense(form, layer, *, rectify=True):
    weight, bias = layer
    out = form @ weight.T
    # The proof target is the real graph. Also charge a single-precision
    # dot product at each source Gemm to guard against near-tie replay.
    n = weight.shape[-1]
    magnitude = (_hull(form).abs() @ weight.abs().T + bias.abs()).hi
    if n > 4096 or not (magnitude <= 1.e30).all():
        raise ArithmeticError("unsupported dense arithmetic range")
    cushion = _out((n + 2) * 6.1e-8 * magnitude + 1.e-30)
    center = out[:, :1] + bias
    center = Ball(center.mid, _out(center.rad + cushion[:, None]))
    out = cat((center, out[:, 1:]), 1)
    if not rectify:
        return out

    slope, shift = relu_envelope(_hull(out))
    linear = out * slope[:, None]
    return cat((linear[:, :1] + shift[:, None], linear[:, 1:]), 1)


def normalized_cube_bounds(scores: Ball, weights: torch.Tensor) -> Ball:
    """Bound sum(w_i z_i^3)/sum(z_i^3) for nonnegative rectified scores.

    First prove that the denominator is positive throughout the box.
    With the other coordinates held fixed, a ratio of two affine functions
    of z_i^3 is monotone or constant. Its extrema occur at endpoints.
    Thus all vertices of the *enclosed score box* suffice, even when the
    score coordinates themselves are correlated.
    """
    if len(scores.shape) != 2 or not 1 <= scores.shape[-1] <= 12:
        raise ValueError("unsupported score dimensions")
    width = scores.shape[-1]
    if weights.shape != (width, 1) or weights.dtype != torch.float64:
        raise ValueError("expected a binary64 weight column")
    lower, upper = scores.lo.clamp_min(0), scores.hi.clamp_min(0)
    valid = torch.isfinite(lower) & torch.isfinite(upper) & (lower <= upper)
    if not valid.all() or not (lower > 0).any(-1).all():
        raise ArithmeticError("undefined or possibly zero normalization denominator")
    masks = torch.arange(1 << width, device=scores.device)[:, None]
    choose = (masks & (1 << torch.arange(width, device=scores.device))).bool()
    z = Ball(torch.where(choose, upper[:, None], lower[:, None]))
    cubes = z * z * z
    values = (cubes @ weights) / cubes.sum(-1, True)
    lo, hi = values.lo.amin((1, 2)), values.hi.amax((1, 2))
    if not (torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all():
        raise ArithmeticError("invalid normalized score enclosure")
    return Ball.endpoints(lo, hi)


def grouped_scores(box: Ball, groups, layers, weights, *, correlated=False) -> Ball:
    """Parallel affine feature maps, followed by two dense layers and normalization.

    Each group is a pair of flattened feature indices and a ReLU flag.
    Retain shared generators when several groups read the same coordinate.
    """
    if len(groups) + 2 != len(layers) or len(box.shape) != 2:
        raise ValueError("inconsistent feature layout")
    affine = Ball(torch.cat((box.mid[:, None], torch.diag_embed(box.rad)), 1))
    features = [_dense(affine[:, :, indices], layer, rectify=relu)
                for (indices, relu), layer in zip(groups, layers)]
    hidden = _dense(cat(features, 2), layers[-2])
    if correlated:
        return correlated_scores(hidden, layers[-1], weights)
    scores = _hull(_dense(hidden, layers[-1]))
    return normalized_cube_bounds(scores, weights)


def correlated_scores(hidden, layer, weights):
    """Enclose a weighted cubic ratio without losing the common output scale.

    Use k > 0 near the score vector and t = sum(k^2*z)/sum(k^3).
    With r = z/t - k, sum(k^2*r) vanishes. The normalized denominator
    therefore has the exact lower bound sum(k^3), since r^2*(3*k+r)
    is nonnegative. Combine the linear term before forming interval hulls.
    """
    w, b = layer
    width = len(w)
    z = _hull(_dense(hidden, layer, rectify=False))
    if not ((z.lo > 0) & torch.isfinite(z.hi)).all():
        raise ArithmeticError("normalization requires positive preactivations")
    k = z.mid / z.mid.mean(1, keepdim=True)
    k2 = Ball(k) * k
    k3 = k2 * k
    den = k3.sum(1, True)
    direction = k2 / den
    scale = (direction * z).sum(1, True)
    if not ((den.lo > 0) & (scale.lo > 0)).all():
        raise ArithmeticError("undefined common scale")
    ref = (k3 * weights.T).sum(1, True) / den
    diff = weights.T - ref
    linear = diff * k2 * 3.
    # k, t and ref are mathematical quantities enclosed by the Balls.
    # Precombine every objective with the last affine map. This retains
    # cancellations in its coefficients even for independent hidden errors.
    proj = Ball(torch.eye(width, device=k.device, dtype=k.dtype)[None]) - direction[:, None] * k[:, :, None]
    objectives = cat((proj, linear[:, None]), 1)
    combined = objectives @ w
    full = hidden @ combined.transpose(1, 2)
    out = _hull(full) + objectives @ b
    magnitude = (_hull(hidden).abs() @ w.abs().T + b.abs()).hi
    guard = _out((w.size(1)+2)*6.1e-8*magnitude + 1.e-30)
    out = Ball(out.mid, _out(out.rad + (objectives.abs() * guard[:, None]).sum(2).hi))
    r = out[:, :-1] / scale
    # sum((weights-ref)*k^3) is exactly zero, so the linear part
    # for r is just the same combination of z/t, without a constant.
    first = out[:, -1:] / scale
    rest = r.square() * (3*k + r)
    if not torch.isfinite(rest.hi).all():
        raise ArithmeticError("invalid cubic remainder")
    rest = Ball.endpoints(torch.zeros_like(rest.hi), rest.hi.clamp_min(0.))
    result = ref + (first + (diff * rest).sum(1, True)) / (den + rest.sum(1, True))
    if not (result.lo.isfinite() & result.hi.isfinite() & (result.lo <= result.hi)).all():
        raise ArithmeticError("invalid correlated score enclosure")
    return result[:, 0]

def split_grouped_scores(box, groups, layers, weights, *, dimensions=4):
    """Independently enclose each batch row using a complete closed-box cover.

    Scores in each row depend only on that row's input. Forming a joint
    Cartesian product across different rows would repeat identical work.
    """
    n, width = box.shape
    count = min(width, dimensions)
    if not 0 <= count <= 6:
        raise ValueError("invalid cover size")
    lower, upper = box.lo, box.hi
    # Prefer wider features; always use the same midpoint for both children.
    order = box.rad.argsort(dim=1, descending=True, stable=True)
    bits = torch.arange(1 << count, device=box.device)
    high = (bits[:, None] & (1 << torch.arange(count,device=box.device))) != 0
    idx = order[:, None, :count].expand(-1,len(bits),-1)
    mask = torch.zeros((n,len(bits),width),device=box.device,dtype=torch.bool)
    right = mask.scatter(2,idx,high.expand(n,-1,-1))
    left = mask.scatter(2,idx,(~high).expand(n,-1,-1))
    lo = torch.where(right, box.mid[:,None], lower[:,None]).flatten(0,1)
    hi = torch.where(left, box.mid[:,None], upper[:,None]).flatten(0,1)
    if not (lo <= hi).all():
        raise ArithmeticError("invalid split endpoints")
    child = Ball.endpoints(lo,hi)
    # Limit the live workspace when many convolutional features are present.
    parts = [grouped_scores(child[i:i+8],groups,layers,weights,correlated=True)
             for i in range(0,len(child),8)]
    result = cat(parts).reshape(n,len(bits))
    return Ball.endpoints(result.lo.amin(1),result.hi.amax(1))
