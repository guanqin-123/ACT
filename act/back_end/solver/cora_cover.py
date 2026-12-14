"""Joint support bounds for a dense ReLU layer with a shared input box.

Individual secants can put unrelated neurons at incompatible corners of
the box. Keep one common input vector for the whole affine objective and
use a diagonal quadratic majorant to bound the cost of choosing phases
jointly. Optimizer iterates are proposals only. Replay every row with
outward arithmetic before tightening any subsequent layer.
"""
from __future__ import annotations

import logging
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball, cat

log = logging.getLogger(__name__)


def _check(deadline):
    if not monotonic() < deadline:
        raise TimeoutError("incomplete shared-input bound")


def _scales(first, w, crossing, slope, deadline, steps):
    """Fit free coordinates of the certificate, independently for each row."""
    kernel, center = (v.mid.float() for v in first)
    weights = w.float()
    g, z = kernel[crossing], center[crossing]
    pos = weights[:, crossing].relu()
    neg = weights[:, crossing].clamp_max(0.)
    slope = slope.float()
    base = (weights * slope) @ kernel
    fixed = base - (weights[:, crossing] * slope[crossing]) @ g
    theta = slope[crossing].expand_as(pos).clone()
    # Initialize the input majorant near the RMS coefficient at independent
    # phases. The proof does not assume any distribution over the phases.
    variance = (pos.square() * theta * (1. - theta)) @ g.square()
    log_rho = (base.square() + 2. * variance + 1.e-9).sqrt().log()
    log_scale = torch.zeros_like(pos)
    lower = theta.clone()
    variables = [t.requires_grad_() for t in (lower, theta, log_rho, log_scale)]
    opt = torch.optim.Adam(variables, lr=.17)
    best = base.new_full((len(w),), torch.inf)
    saved = [p.detach().clone() for p in variables]
    for j in range(steps):
        _check(deadline)
        rho, scale = log_rho.exp(), log_scale.exp()
        coeff = neg * lower + pos * theta
        a = fixed + coeff @ g
        inv_a = a / rho
        gram = (g / rho[:, None]) @ g.T
        diag = (gram.abs() * (pos * scale)[:, None]).sum(2) * pos / scale
        h = pos * (z + inv_a @ g.T)
        base_cost = coeff @ z + .5 * (rho + inv_a * a).sum(1)
        active = (1. - theta) * h + .5 * diag * (1. - theta).square()
        inactive = -theta * h + .5 * diag * theta.square()
        cost = base_cost + torch.maximum(active, inactive).sum(1)
        improve = cost.detach() < best
        saved = [torch.where(improve[:, None], p.detach(), prev)
                 for p, prev in zip(variables, saved)]
        best = torch.minimum(cost.detach(), best)
        if j + 1 == steps:
            break
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = .17 * .5**(5 * j / steps)
        cost.sum().backward()
        opt.step()
        with torch.no_grad():
            lower.clamp_(0., 1.)
            theta.clamp_(0., 1.)
    lower, theta, log_rho, log_scale = saved
    return (lower.double(), theta.double(), log_rho.double().clamp(-30., 30.).exp(),
            log_scale.double().clamp(-20., 20.).exp())


def _joint_upper(first, w, b, crossing, slope, scales):
    """Certify upper bounds on w @ ReLU(G x + z) + b for |x| <= 1.

    Negative coefficients use an affine minorant. Each positive coefficient
    keeps its exact binary selector p. Write p = theta + s, yielding
    d + a.x + s.(h + B x). Young's inequality bounds the x terms by
    sum(rho + (a + B.T s)^2 / rho) / 2. For Q = B diag(1/rho) B.T,
    diag((abs(Q) @ scale) / scale) dominates Q by pairwise weighted squares.
    Each remaining scalar term takes its maximum at one of its two phases.
    """
    kernel, center = first
    lower, theta, rho, scale = scales
    if (not bool((rho > 0.).all()) or not bool((scale > 0.).all())
            or not all(bool(t.isfinite().all()) for t in scales)):
        raise ArithmeticError("invalid quadratic scales")
    theta = Ball(theta.clamp(0., 1.))
    # Drop uncertain terms from the fixed affine part. The caller supplies
    # slopes of exactly zero or one at all remaining coordinates.
    fixed = Ball(w) * torch.where(crossing, 0., slope)
    pos = w[:, crossing].relu()
    linear = Ball(w[:, crossing].clamp_max(0.)) * lower.clamp(0., 1.) + theta * pos
    g, z = kernel[crossing], center[crossing]
    a = fixed @ kernel + linear @ g
    offset = fixed @ center + linear @ z + b
    normalized = a / rho
    gram = (g / rho[:, None]) @ g.T
    diagonal = (gram.abs() * (Ball(pos) * scale)[:, None]).sum(2) * pos / scale
    h = (z + normalized @ g.T) * pos
    constant = offset + (a * normalized + rho).sum(1) * .5
    active = (1. - theta) * h + diagonal * (1. - theta).square() * .5
    inactive = -theta * h + diagonal * theta.square() * .5
    selector_max = torch.maximum(active.hi, inactive.hi)
    return (constant + Ball(selector_max).sum(1)).hi


@torch.no_grad()
def second_bound(first, second, lo, hi, deadline, *, steps=20, batch=32):
    """Enclose every second-layer preactivation including affine roundoff."""
    _check(deadline)
    weight, bias = second
    if not bool((lo <= hi).all()):
        raise ArithmeticError("inverted first-layer range")
    crossing = (lo < 0.) & (hi > 0.)
    slope = torch.where(crossing, hi / (hi-lo), (lo >= 0.).double()).clamp(0., 1.)
    # ReLU is nonnegative, so a row of upper endpoints bounds all choices
    # of its coefficients, including both signs of a queried output.
    w = torch.cat((weight.hi, -weight.lo))
    b = torch.cat((bias.hi, -bias.lo))
    if not bool(crossing.any()):
        coeff = Ball(w) * slope
        high = (coeff @ first[1] + b + (coeff @ first[0]).abs().sum(1)).hi
    else:
        values = []
        for start in range(0, len(w), batch):
            _check(deadline)
            sl = slice(start, start + batch)
            with torch.enable_grad():
                scales = _scales(first, w[sl], crossing, slope, deadline, steps)
            values.append(_joint_upper(first, w[sl], b[sl], crossing, slope, scales))
        high = torch.cat(values)
    _check(deadline)
    if not bool(high.isfinite().all()):
        raise ArithmeticError("invalid joint range")
    upper, negative = high.chunk(2)
    log.info("[joint-cover] first crossing=%d second live=%d always active=%d",
             int(crossing.sum()), int((upper > 0.).sum()), int((negative < 0.).sum()))
    return -negative, upper


def _prefix(layers, boxes, final):
    """Keep exact residuals u = relu(z)-m*z = relu((1-2*m)*z), m in {0,1}.

    All stable phases are substituted exactly. For the other units, express
    preactivations in terms of the original normalized input and earlier
    residuals, retaining arithmetic guards in the affine coefficients.
    """
    kernel, center = layers[0]
    count = sum(int(((lo < 0.) & (hi > 0.)).sum()) for lo, hi in boxes)
    axes = torch.eye(count, dtype=center.mid.dtype, device=center.device)
    influence = Ball(axes.new_zeros(len(center), count))
    cap, offsets, inputs, residuals = [], [], [], []
    cursor = 0
    for (lo, hi), (w, b) in zip(boxes, tuple(layers[1:]) + (final,), strict=True):
        lo, hi = lo[0], hi[0]
        uncertain = (lo < 0.) & (hi > 0.)
        on = (lo >= 0.) | (uncertain & (center.mid >= 0.))
        sign = torch.where(on[uncertain], -1., 1.).double()
        cap.append(torch.where(on[uncertain], -lo[uncertain], hi[uncertain]))
        offsets.append(center[uncertain] * sign)
        inputs.append(kernel[uncertain] * sign[:, None])
        residuals.append(influence[uncertain] * sign[:, None])
        stride = len(sign)
        tap = axes.new_zeros(len(lo), count)
        tap[uncertain] = axes[cursor:cursor+stride]
        cursor += stride
        fixed = w * on.double()
        center = fixed @ center + b
        kernel = fixed @ kernel
        influence = fixed @ influence + w @ tap
    return (torch.cat(cap), cat(offsets), cat(inputs), cat(residuals)), (center, kernel, influence)


def _largest_direction(multiply, diagonal, prev):
    """Warm-start a Rayleigh proposal. Only interval replay certifies PSD."""
    with torch.no_grad():
        if prev is None:
            i = torch.arange(diagonal.shape[1], dtype=diagonal.dtype, device=diagonal.device)
            prev_v = torch.stack((torch.cos(i), torch.cos(i * 3.93)), 0)
            v = prev_v[None].expand(len(diagonal), -1, -1)
        else:
            v = prev
        v = torch.nn.functional.normalize(v, dim=2)
        small = diagonal.abs().mean(1)[:, None, None] * .03 + 1.e-7
        for _ in range(14 if prev is None else 6):
            y = multiply(v)
            theta = (y * v).sum(2, keepdim=True).clamp_min(0.)
            denom = (theta - diagonal[:, None]).maximum(theta * .25 + small)
            v = torch.nn.functional.normalize(v + .5 * (y - theta * v) / denom, dim=2)
        values = (v * multiply(v)).sum(2)
        direction = torch.where((values[:, 0] >= values[:, 1])[:, None], v[:, 0], v[:, 1])
    return direction, v


def _prefix_multipliers(shared, objective, deadline, steps):
    """Fit equality and inequality multipliers for all residuals at once.

    Repeatedly building the dense batch of Gram matrices is expensive.
    Apply the symmetric quadratic form through its original factors.
    Only the last, certified pass needs the complete matrices.
    """
    cap, a, g, r = shared
    cap, a, g, r = cap.float(), a.mid.float(), g.mid.float(), r.mid.float()
    c, x, w = (v.mid.float() for v in objective)
    beta = torch.zeros_like(w)
    lam_log = ((w.relu() + .005) / (cap - a).clamp_min(.1)).log()
    scale_log = (-.5 * cap.clamp_min(1.e-5).log()).repeat(len(w), 1)
    center = torch.zeros_like(w)
    squared = g.square()
    rho_log = (x.abs() + (w.relu().square() @ squared + 1.e-9).sqrt()).log()
    parameters = [v.requires_grad_() for v in (beta, lam_log, scale_log, center, rho_log)]
    optimizer = torch.optim.Adam(parameters, lr=.12)
    prev = None
    for j in range(steps):
        _check(deadline)
        lam, rho, scale = lam_log.exp(), rho_log.exp(), scale_log.exp()
        scaled = cap * scale

        def multiply(block):
            u = block * scaled[:, None]
            lu = u * lam[:, None]
            shared_input = ((lu @ g) / rho[:, None]) @ g.T
            # r is strictly lower triangular. Include both orientations.
            result = (shared_input + u @ r.T) * lam[:, None] + lu @ r
            return scaled[:, None] * (.5 * result - lu)

        with torch.no_grad():
            diag = scaled.square() * (.5 * lam.square() * (rho.reciprocal() @ squared.T) - lam)
        direction, prev = _largest_direction(multiply, diag, prev)
        trial = scaled * direction
        product = trial * lam
        estimate = (.5 * (product @ g).square() / rho).sum(1)
        estimate = estimate + ((trial @ r.T - trial) * product).sum(1)
        if j + 1 == steps:
            break
        v = x - beta @ g
        offset = c - beta @ a + .5 * (rho + v.square() / rho).sum(1)
        lin = (w + beta - beta @ r + lam * (a + (v / rho) @ g.T)) * cap
        d = estimate[:, None].clamp_min(0.) / scale.square()
        trial = cap * center
        product = trial * lam
        q = ((((product @ g) / rho) @ g.T + trial @ r.T) * lam + product @ r)
        q = (.5 * q - product) * cap
        grad = lin + 2. * q + d * (1. - 2. * center)
        cost = offset + ((lin + q + d * (1. - center) - grad) * center + grad.relu()).sum(1)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = .12 * .5**(4 * j / steps)
        cost.sum().backward()
        optimizer.step()
        with torch.no_grad():
            beta.clamp_min_(0.)
            center.clamp_(0., 1.)
    return tuple(v.detach().double() for v in (beta, lam, scale, center, rho, estimate))


def _positive_majorant(h, scale, estimate):
    """Certify diag(d) >= h even if the approximate factorization fails.

    For any finite triangular L, the residual R = H - diag(d) + LL^T
    obeys R <= diag(abs(R) 1) by weighted squares. Only the outward
    reconstruction is trusted. The Rayleigh estimate and the Cholesky
    routine affect tightness alone.
    """
    proposal = estimate[:, None].clamp_min(0.) / scale.square()
    jitter = h.mid.abs().amax((1,2))[:, None]*1.e-9 + 1.e-14
    d = 1.04 * proposal + jitter
    for factor in (1.04, 1.3, 2., 4.):
        candidate = proposal * factor + jitter
        raw, info = torch.linalg.cholesky_ex(torch.diag_embed(candidate) - h.mid)
        mask = (info == 0) & torch.isfinite(raw).all((1, 2))
        if factor == 1.04:
            done = mask
            chosen = torch.where(mask[:, None, None], raw, 0.)
        else:
            use = mask & ~done
            d = torch.where(use[:, None], candidate, d)
            chosen = torch.where(use[:, None, None], raw, chosen)
            done = mask | done
        if bool(done.all()):
            break
    residual = h - torch.diag_embed(d) + Ball(chosen) @ chosen.transpose(1, 2)
    return (Ball(d) + residual.abs().sum(2)).hi.clamp_min(0.)


def _prefix_upper(shared, objective, params):
    """Replay a quadratic outer bound for the complete ReLU prefix.

    With z=a+Gx+Ru, the hinges obey u>=z and u*(z-u)=0. Add
    beta*(u-z) + lambda*u*(z-u) to the objective. Eliminate x with
    Young's inequality, then bound the residual quadratic over y=u/U.
    After adding d*y*(1-y) the objective is concave, so its tangent
    at any center is an upper bound over the entire unit box.
    """
    U, a, g, r = shared
    c, x, w = objective
    beta, lam, scale, center, rho, estimate = params
    if (not all(bool(v.isfinite().all()) for v in params)
            or not bool((scale > 0.).all() & (rho > 0.).all())):
        raise ArithmeticError("invalid prefix multipliers")
    beta = Ball(beta.clamp_min(0.))
    v = x - beta @ g
    vnorm = v / rho
    offset = c - beta @ a + (v * vnorm + rho).sum(1) * .5
    lin = (w + beta - beta @ r + (a + vnorm @ g.T) * lam) * U
    h = ((g/rho[:, None]) @ g.T) * lam[:, None] * lam[:, :, None] * .5
    h = h + r * lam[:, :, None] - torch.diag_embed(lam)
    h = (h + h.transpose(1, 2)) * .5 * U[:, None] * U[None,:]
    d = _positive_majorant(h, scale, estimate)
    y = Ball(center.clamp(0.,1.))
    q = (h * y[:, None]).sum(2)
    grad = lin+2. * q + (1. - 2. * y) * d
    return (offset + ((lin + q + (1. - y) * d - grad) * y + grad.clamp_min(0.)).sum(1)).hi


@torch.no_grad()
def prefix_bound(layers, boxes, layer, lo, hi, deadline, *, steps=112, batch=64):
    """Try a single joint quadratic constraint system on small prefixes."""
    started = monotonic()
    _check(deadline)
    count = sum(int(((l < 0.) & (h > 0.)).sum()) for l, h in boxes)
    # The certified replay stores a dense matrix per output row. A skipped
    # prefix keeps its existing dual bounds and cannot certify a new row.
    if not 1 <= count <= 500 or steps < 1:
        return lo, hi
    shared, objective = _prefix(layers, boxes, layer)
    upper, lower = hi.clone(), lo.clone()
    undecided = torch.where((hi > 0.) & (lo < 0.))[0]
    for sign in (1, -1):
        todo = undecided if sign == 1 else undecided[upper[undecided] > 0.]
        for ids in todo.split(batch):
            if not len(ids):
                continue
            _check(deadline)
            rows = tuple(v[ids] if sign == 1 else -v[ids] for v in objective)
            with torch.enable_grad():
                params = _prefix_multipliers(shared, rows, deadline, steps)
            _check(deadline)
            value = _prefix_upper(shared, rows, params)
            if sign == 1:
                upper[ids] = torch.minimum(hi[ids], value)
            else:
                lower[ids] = torch.maximum(lo[ids], -value)
    _check(deadline)
    log.info("[joint-cover] prefix=%d hinges=%d live=%d -> %d fixed on=%d -> %d time=%.3fs",
             len(layers), count, int((hi > 0.).sum()), int((upper > 0.).sum()),
             int((lo > 0.).sum()), int((lower > 0.).sum()), monotonic() - started)
    return lower, upper
