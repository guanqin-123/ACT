"""Affine covers for two closed-loop state transitions with a shared invariant.

Cart-pole has three actuator regimes. In the linear regime substitute the
unclipped actuator for the pole angle.
In the two saturated regimes use the original state and an exact constant
actuator. Each regime includes its boundary. A duplicate at a knee is safe.
"""
from __future__ import annotations

import torch

from act.back_end.interval_arithmetic import Ball, cat, relu_envelope
from act.back_end.solver.predictor import _affine, _apply, _clip, _cover, _range


def _inverse_action(controller):
    # z = (x0, dot(controller, x), x2, x3). Solve for x1 without
    # treating any rounded coefficient of the inverse map as exact.
    gain = controller[1, 0]
    if not bool(gain.isfinite() & (gain != 0)):
        raise ValueError("singular controller substitution")
    matrix = torch.eye(4, dtype=controller.dtype, device=controller.device)
    matrix[:, 1] = -controller[:, 0]
    matrix[1, 1] = 1.
    denom = controller.new_ones(4)
    denom[1] = gain
    return Ball(matrix) / denom


def _relu_layers(z, layers, w, b):
    for index in layers:
        z = _affine(z, w[index], b[index])
        if index != layers[-1]:
            z = _apply(z, *relu_envelope(_range(z)))
    return z


def _bounds(w, b, lo, hi, mode, inverse, limits, priority):
    box = Ball.endpoints(lo, hi)
    z = Ball(box.mid), Ball(torch.diag_embed(box.rad))
    if mode == 0:
        action = z[0][:, 1:2], z[1][:, :, 1:2]
        x = z[0] @ inverse, z[1] @ inverse
        angle = _range(x)[:, 1]
        region = torch.minimum((angle - limits[0, 1]).hi, (-angle + limits[1, 1]).hi)
    else:
        x = z
        raw = _range(_affine(x, w[9], b[9]))[:, 0]
        region = (raw * mode - 1.).hi
        action = Ball(lo.new_full((len(lo), 1), mode)), Ball(lo.new_zeros(len(lo), 4, 1))

    upper, split = _signed_pair(w, b, lo, hi, priority, x, action, drive_node=16)
    return torch.minimum(upper, region), split


def _signed_pair(w, b, lo, hi, priority, x, action, *, drive_node):
    """The checked Gemm selectors append normalized controls to the state."""
    i = drive_node
    normal = _affine(x, w[7], b[7])
    drive = _affine(action, w[i], b[i])
    joint = cat((normal[0], drive[0]), 1), cat((normal[1], drive[1]), 2)
    delta = _affine(_relu_layers(joint, (i+3, i+5, i+7), w, b), w[i+8], b[i+8])
    nxt = _clip((x[0] + delta[0], x[1] + delta[1]), b[i+10])
    pair = cat((x[0], nxt[0])), cat((x[1], nxt[1]))
    center, grad = _relu_layers(pair, (0, 2, 4), w, b)
    n = len(lo)
    a, d = -grad[:n, :, 0], grad[n:, :, 0]
    # Both -V(x) and V(next) must be nonnegative. For a shared affine
    # box, support of a convex combination is piecewise linear in its
    # weight. Try each coefficient zero and both endpoints. Ball checks
    # every weight and its complement even if the proposed knot is inexact.
    diff = d.mid - a.mid
    knots = torch.where(diff != 0., d.mid / diff, 0.).clamp(0., 1.)
    weights = Ball(torch.cat((knots, lo.new_zeros(n, 1), lo.new_ones(n, 1)), 1))
    complement = 1. - weights
    offset = -center[:n] * weights + center[n:] * complement
    slope = a[:, None] * weights[:, :, None] + d[:, None] * complement[:, :, None]
    upper = (offset + slope.abs().sum(2)).hi.amin(1)
    split = ((hi-lo)*priority + a.mid.abs() + d.mid.abs()).argmax(1)
    return upper, split


@torch.no_grad()
def cover_unicycle(w, b, lo, hi, deadline):
    """The two unicycle action coordinates are already affine on the whole box."""
    bounds = w[0].new_tensor([[lo, hi]])

    def support(left, right):
        box = Ball.endpoints(left, right)
        x = Ball(box.mid), Ball(torch.diag_embed(box.rad))
        action = _affine(x, w[9], b[9])
        return _signed_pair(w, b, left, right, .1, x, action, drive_node=10)

    return _cover(bounds, support, deadline, batch=8192 if bounds.is_cuda else 1024)


@torch.no_grad()
def cover_cart_pole(w, b, lo, hi, deadline):
    """Use independent closed covers, requiring all three to finish."""
    limits = w[0].new_tensor([lo, hi])
    inverse = _inverse_action(w[9])
    for mode in (-1, 1, 0):
        bounds = limits.clone()
        if mode == 0:
            bounds[:, 1] = bounds.new_tensor([-1., 1.])
        priority = limits.new_tensor([2., 1., 1., 1.] if mode == 0 else [2., 6., 1., 1.])

        def support(left, right):
            return _bounds(w, b, left, right, mode, inverse, limits, priority)

        if not _cover(bounds[None], support, deadline, batch=8192 if limits.is_cuda else 1024):
            return False
    return True
