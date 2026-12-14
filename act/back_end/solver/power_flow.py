"""Interval certificates for AC line limits and nodal power balance.

Each supported export has a fixed ordering of coefficient tensors and head
operations. The adapter binds that layout and the physical constants.
The learned affine layers are read from the model being certified.
"""
from fractions import Fraction
import time

import torch

from act.back_end.interval_arithmetic import Ball, cat
from act.back_end.solver.directional import directional_upper


def _spline(param, index, lo, hi):
    """Each linear segment attains its extrema at a knot or box endpoint."""
    knots = param(index, 1)
    # Adding clamped knots gives a rectangular batch, including both ends.
    points = torch.cat((lo[:, None], hi[:, None],
                        knots.expand(len(lo), -1).clamp(lo[:, None], hi[:, None])), dim=1)
    y = ((Ball(points[:, :, None]) - knots).clamp_min(0) @ param(index + 2, 1)
         + param(index + 3, 1))
    return Ball.endpoints(y.lo.amin(1), y.hi.amax(1))


def _residual_wave(param, index, lo, hi):
    """Enclose t * spline(abs(t)) on closed intervals of signed arguments."""
    knots, delta = param(index, 1), param(index + 2, 1)
    # Every hinge has a nonpositive coefficient. The multiplying spline
    # is nonincreasing on [0, infinity), so its endpoint range is exact.
    if not bool((delta <= 0).all()):
        raise ValueError("nonmonotone multiplier spline")
    steps = torch.arange(129, dtype=lo.dtype, device=lo.device) / 128.
    cuts = lo[:, None] + (hi - lo)[:, None] * steps
    cuts[:, 0], cuts[:, -1] = lo, hi
    a, b = cuts[:, :-1], cuts[:, 1:]
    if not bool((a <= b).all()):
        raise ValueError("invalid argument cover")
    def multiplier(x):
        return (Ball(x[:, :, None]) - knots).clamp_min(0.) @ delta + param(index + 4, 1)
    minimum = torch.maximum(a, -b).clamp_min(0.)
    maximum = torch.maximum(a.abs(), b.abs())
    coeff = Ball.endpoints(multiplier(maximum).lo, multiplier(minimum).hi)
    value = Ball.endpoints(a, b) * coeff
    return Ball.endpoints(value.lo.amin(1), value.hi.amax(1))


def _line_coordinates(param, line, native):
    """Locate the two bus voltages and angles in the unsliced affine output."""
    width = len(param(6, 2))
    angles = len(param(13 if native else 18, 1))
    buses = width - angles
    voltages = angles - buses
    i, j = (int(param(node, 1)[line]) for node in ((52, 54) if native else (57, 59)))
    if not (0 <= voltages and 0 <= i < buses and 0 <= j < buses):
        raise ValueError("invalid line endpoints")
    return voltages + i, voltages + j, angles + i, angles + j


def angle_vertices(param, line, native, lo, hi, deadline):
    """Propose vertices from affine phase-difference objectives, never a verdict.

    Start at the positive supports of the first layer. Fixing the resulting
    ReLU phases makes the angle difference affine. Its two signed supports
    expose additional phases. Each proposed extremum still needs ONNX replay.
    """
    _, _, i, j = _line_coordinates(param, line, native)
    layers = [(param(k, 1).to(lo), param(k, 2).to(lo)) for k in (0, 2, 4, 6)]
    w, b = layers[-1]
    angle = w[i] - w[j]
    offset = b[i] - b[j]
    x = torch.where(layers[0][0] > 0, hi, lo)
    for _ in range(5):
        if time.monotonic() >= deadline:
            return
        phases = []
        y = x
        for weight, bias in layers[:-1]:
            y = (y @ weight.T + bias).relu()
            phases.append(y > 0)
        value = y @ angle + offset
        yield x[value.abs().argmax()].reshape(1, -1)
        row = angle * value.sign()[:, None]
        for (weight, _), active in zip(layers[-2::-1], reversed(phases), strict=True):
            row = (row * active) @ weight
        x = torch.where(row > 0, hi, torch.where(row < 0, lo, (lo + hi) / 2))


def _sigmoid(lo, hi):
    """Use monotonicity to avoid taking a reciprocal of a wide interval."""
    def value(q):
        return 1. / (1. + Ball(-q).exp())
    return Ball.endpoints(value(lo).lo, value(hi).hi)


def thermal_upper(param, inputs, line, deadline, *, residual=False, native=False):
    """Cover the second voltage activation by contiguous closed intervals."""
    layers = [(param(i, 1), param(i, 2)) for i in (0, 2, 4, 6)]
    i, j, u, v = _line_coordinates(param, line, native)
    eye = torch.eye(len(layers[-1][1]), device=inputs.device, dtype=torch.float64)
    a, d = eye[i], eye[j]
    angle = eye[u] - eye[v]
    # A dyadic tilt retains angle/voltage correlation in the spline head.
    tilt = 1 / 64
    rows = torch.stack((a, -a, d, -d, angle, -angle, angle - tilt * d))
    au, na, du, nd, tu, nt, tilted = directional_upper(layers, inputs, rows, deadline)
    edges = torch.linspace(-nd, du, 257, dtype=du.dtype, device=du.device)
    edges[0], edges[-1] = -nd, du
    if not bool((edges[1:] >= edges[:-1]).all()):
        raise ValueError("inverted voltage cover")
    tmax = torch.minimum(tu, (Ball(edges[1:]) * tilt + tilted).hi)
    active = tmax >= -nt
    if not bool(active.any()) or not bool(tmax.isfinite().all()):
        raise ValueError("invalid angle cover")

    def voltage(bus, lo, hi):
        if native:
            return _sigmoid(lo, hi) * param(13, 1)[bus] + param(14, 1)[bus]
        return _spline(param, 14, lo, hi) * param(18, 1)[bus] + param(19, 1)[bus]

    v1 = voltage(i, -na[None], au[None])
    v2 = voltage(j, edges[:-1][active], edges[1:][active])
    angles = (-nt.expand_as(tmax[active]), tmax[active])
    if native:
        # On [-1,1] sine increases and cosine decreases with absolute angle.
        x, y = angles
        sx, cx = _sincos(Ball(x))
        sy, cy = _sincos(Ball(y))
        sine = Ball.endpoints(sx.lo, sy.hi)
        cosine = Ball.endpoints(torch.minimum(cx.lo, cy.lo),
                                torch.where((x <= 0) & (y >= 0), 1., torch.maximum(cx.hi, cy.hi)))
    elif residual:
        # The pinned graph uses a period of 4*k and a quarter period k,
        # exactly related in binary32. On [-1,1] the floor and absolute
        # value folds reduce to t for sine and k-|t| for cosine.
        quarter = param(66, 1)
        x, y = angles
        if not bool(((x >= -1.) & (y <= 1.)).all()):
            raise ValueError("unverified angular fold")
        z = Ball(quarter) - torch.maximum(x.abs(), y.abs())
        cosine = _residual_wave(param, 99, z.lo, quarter.expand_as(x))
        sine = _residual_wave(param, 137, x, y)
    else:
        cosine = _spline(param, 67, *angles)
        sine = _spline(param, 73, *angles)
    # Factor the common voltage before bounding the residual. All six
    # coefficients are retained, including nonzero line conductances.
    shift = -14 if native else 66 if residual else 0
    def k(node):
        return param(node + shift, 0)[line]
    p = v1 * (v1 * k(83) + v2 * cosine * k(85) + v2 * sine * k(88))
    q = v1 * (v1 * k(91) - v2 * cosine * k(93) + v2 * sine * k(96))
    rating = param(104, 0) if native else param(114 + shift, 1)
    return float((p.square() + q.square() - rating[line]).hi.max())


def _sincos(x):
    # Real Taylor expansions of order 18, absolute remainder <= 1/19! < 9e-18.
    if not bool((x.abs().hi <= 1.).all()):
        raise ValueError("angle outside replay range")
    power = Ball(torch.ones_like(x.mid))
    s, c = 0., power
    for k in range(1, 19):
        power = power * x / k
        if k % 2:
            s = s + power * (-1 if k%4==3 else 1)
        else:
            c = c + power * (-1 if k%4==2 else 1)
    error = Ball(torch.zeros_like(x.mid),1.e-17)
    return s+error, c+error


def _affine_regions(p, box, weight, bias, layer=0, budget=3):
    """Every possible phase has a covering affine map on the original box."""
    w, b = p[layer]
    weight, bias = Ball(w) @ weight, Ball(w) @ bias + b
    if layer == 6:
        yield weight, bias
        return
    z = weight @ box + bias
    positive, negative = z.lo >= 0, z.hi <= 0
    ambiguous = torch.nonzero(~(positive | negative)).flatten()
    if len(ambiguous) > budget:
        raise ValueError("too many uncertain ReLU phases")
    for bits in range(1 << len(ambiguous)):
        mask = positive.double()
        for k, index in enumerate(ambiguous):
            mask[index] = (bits >> k) & 1
        yield from _affine_regions(p, box, weight * mask[:, None], bias * mask,
                                   layer + 2, budget - len(ambiguous))


def active_balance(p, box, *, include_reactive=False):
    """Bound active residuals and, if needed, the following reactive block."""
    identity = Ball(torch.eye(len(box), dtype=torch.float64, device=box.device))
    regions = _affine_regions(p, box, identity, Ball(torch.zeros_like(box.mid)))
    values = [_balance_map(p, box, identity, weight, bias, include_reactive)
              for weight, bias in regions]
    return Ball.endpoints(torch.stack([v.lo for v in values]).amin(0),
                          torch.stack([v.hi for v in values]).amax(0))


def _balance_map(p, box, identity, weight, bias, include_reactive=False):
    # Evaluate each affine extension on the whole box. Its Jacobian only
    # has to enclose this smooth extension, even beyond its phase region.
    buses, generators = p[133].shape
    loads = p[126].shape[1]
    voltage = 2 * generators
    angles = voltage + buses
    if len(weight) != angles + buses or not bool((p[158] == 0).all()):
        raise ValueError("unsupported winding or shunt")
    f, t = p[51].long(), p[53].long()
    delta = weight[angles+f] - weight[angles+t]
    shift = bias[angles+f] - bias[angles+t]

    def evaluate(x):
        z = weight[:angles] @ x + bias[:angles]
        a = _sigmoid(z.lo, z.hi)
        y = a * p[13][0] + p[14][0]
        dy = (a * (1.-a) * p[13][0])[:,None] * weight[:angles]
        angle = delta @ x + shift
        sn, cs = _sincos(angle)
        u, v = y[voltage+f], y[voltage+t]
        du, dv = dy[voltage+f], dy[voltage+t]
        product = u * v
        dproduct = u[:,None]*dv + v[:,None]*du
        co, si = product*cs, product*sn
        dco = cs[:,None]*dproduct - si[:,None]*delta
        dsi = sn[:,None]*dproduct + co[:,None]*delta
        pf = u.square()*p[68] + co*p[70] + si*p[73]
        pt = v.square()*p[84] + co*p[70] - si*p[87]
        df = (2*u*p[68])[:,None]*du + dco*p[70][:,None] + dsi*p[73][:,None]
        dt = (2*v*p[84])[:,None]*dv + dco*p[70][:,None] - dsi*p[87][:,None]
        gen, load, frm, to = (Ball(p[j]) for j in (133,126,139,143))
        value = gen @ y[:generators] - load @ x[:loads] - to @ pt - frm @ pf
        jac = gen @ dy[:generators] - load @ identity[:loads] - to @ dt - frm @ df
        if not include_reactive:
            return value, jac
        # The exported reactive balance uses a separate load slice and
        # adds shunt susceptance times squared voltage at every bus.
        qf = u.square()*p[76] - co*p[78] + si*p[81]
        qt = v.square()*p[90] - co*p[78] - si*p[93]
        dqf = (2*u*p[76])[:,None]*du - dco*p[78][:,None] + dsi*p[81][:,None]
        dqt = (2*v*p[90])[:,None]*dv - dco*p[78][:,None] - dsi*p[93][:,None]
        volts = y[voltage:angles]
        q = (gen @ y[generators:voltage] - load @ x[loads:2*loads]
             - to @ qt - frm @ qf + volts.square()*p[164])
        dq = (gen @ dy[generators:voltage] - load @ identity[loads:2*loads]
              - to @ dqt - frm @ dqf + (2*volts*p[164])[:,None]*dy[voltage:angles])
        return cat((value, q)), cat((jac, dq))

    mid, _ = evaluate(Ball(box.mid))
    _, jac = evaluate(box)
    return mid + jac @ Ball(torch.zeros_like(box.mid), box.rad)


def _spline_range(param, inputs):
    # The original Sigmoid replacement is a continuous affine spline with
    # potentially nonconstant tails. Include both reachable endpoints and
    # every knot, even if the knot lies outside the input interval.
    z = inputs
    for i in (0, 2, 4, 6):
        z = z @ param(i, 1).T + param(i, 2)
        if i != 6:
            z = z.clamp_min(0.)
    knots = param(14, 1)
    points = torch.cat((z.lo, z.hi, knots))
    values = (Ball(points[:, None]) - knots).clamp_min(0.) @ param(16, 1) + param(17, 1)
    return Ball.endpoints(values.lo.min(), values.hi.max())


def head_bounds(param, inputs, rows, spline):
    scale, bias = (param(18, 1), param(19, 1)) if spline else (param(13, 1), param(14, 1))
    if not rows or any(not 0 <= index < len(scale) for index, _, _ in rows):
        raise ValueError("property outside bounded prefix")
    if spline:
        # Interval multiplication handles either sign and zero scales.
        head = _spline_range(param, inputs) * scale + bias
        lower, upper = head.lo, head.hi
    for index, above, threshold in rows:
        if spline:
            edge = Fraction(float((upper if above else lower)[index]))
            strict = False
        else:
            # Every finite real argument yields 0 < sigmoid(x) < 1.
            # A zero scale collapses the open interval to a singleton.
            w, b = Fraction(float(scale[index])), Fraction(float(bias[index]))
            edge = (max if above else min)(b, b + w)
            strict = w != 0
        gap = threshold - edge if above else edge - threshold
        if gap < 0 or (gap == 0 and not strict):
            return False
    return True
