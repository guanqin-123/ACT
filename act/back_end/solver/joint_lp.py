"""Primal proposals for conjunctions of unsafe linear output constraints.

An axial secant LP can cross several ReLU phases in a single proposal. The
secants are not bounds on the nonlinear network. Neither LP feasibility nor
infeasibility is a verification result, and no subbox is ever pruned here.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import torch

from act.front_end.specs import OutKind

log = logging.getLogger(__name__)


def _proposal(slack, change, deadline, budget):
    """Minimize the worst normalized residual using at most one move per axis."""
    from scipy.optimize import linprog

    # HiGHS needs host arrays. Transfer only the small linear system once.
    data = torch.cat((slack.reshape(1, -1), change)).cpu().numpy()
    slack, change = data[0], data[1:]
    n = len(change) // 2
    m = len(slack)
    # Interpolation on each coordinate stays in its original input box.
    # Limit the total movement so interactions between secants stay local.
    a = np.vstack((np.column_stack((change.T, -np.ones(m))),
                   np.column_stack((np.eye(n), np.eye(n), np.zeros(n))),
                   np.r_[np.ones(2 * n), 0.]))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    solution = linprog(np.r_[np.zeros(2 * n), 1.], A_ub=a,
                       b_ub=np.r_[-slack, np.ones(n), budget],
                       bounds=[(0., 1.)] * (2 * n) + [(None, None)],
                       method="highs", options={"time_limit": remaining})
    if not solution.success or not np.isfinite(solution.x).all():
        return None
    return solution.x[:-1]


@torch.no_grad()
def _secant_start(residual, lo, hi, anchor, deadline):
    """A full-box LP can cross phases invisible to the center Jacobian.

    Either side of each axis can contribute to the proposal. Re-evaluate
    the resulting point on the network before any affine bundle updates.
    """
    if time.monotonic() >= deadline:
        return None
    shifts = torch.cat([torch.diag((bound - anchor).flatten()) for bound in (lo, hi)])
    base = residual(anchor)
    values = []
    for block in shifts.split(16):
        if time.monotonic() >= deadline:
            return None
        values.append(residual(anchor + block))
    change = torch.cat(values) - base
    weights = _proposal(base, change, deadline, anchor.numel())
    if weights is None:
        return None
    move = torch.as_tensor(weights, dtype=lo.dtype, device=lo.device) @ shifts
    return (anchor + move).clamp(lo, hi)


@torch.no_grad()
def joint_candidates(model, wrapped, deadline, *, iterations=32, secant_seed=False):
    """Yield only concrete inputs for the caller's independent witness replay."""
    spec = wrapped.output_spec.spec
    box = wrapped.input_spec.spec
    lo, hi = box.lb, box.ub
    if (spec.kind != OutKind.UNSAFE_LINEAR or spec.c is None or spec.d is None
            or lo.ndim != 2 or lo.shape[0] != 1 or not 1 <= lo.numel() <= 512
            or not 2 <= spec.d.numel() <= 64):
        return
    if lo.dtype == torch.float64 or secant_seed:
        yield from _bundle_candidates(model, box, spec, deadline, secant_seed=secant_seed)
        return
    rhs = spec.d.flatten()
    matrix = spec.c.reshape(len(rhs), -1)

    def slack(x):
        values = torch.cat([model(block).reshape(len(block), -1) for block in x.split(32)])
        return values @ matrix.T - rhs

    center = (lo + hi) * .5
    initial = slack(center)
    # Give small constraints a voice even when output scales differ greatly.
    for exponent, budget in ((.75, 64.), (.75, 8.), (.5, 32.), (1., 16.)):
        scale = initial.abs().clamp_min(1.e-6).pow(exponent)
        x = center
        radius = 1.
        for step in range(iterations):
            if time.monotonic() >= deadline or radius < 1.e-4:
                break
            gx = slack(x)
            moves = torch.cat([torch.diag((t - x).flatten()) for t in (lo, hi)]) * radius
            change = (slack(x + moves) - gx) / scale
            proposal = _proposal(gx / scale, change, deadline, budget)
            if proposal is None:
                return
            delta = torch.as_tensor(proposal, dtype=x.dtype, device=x.device) @ moves
            trials = torch.vstack([x + amount * delta for amount in (1., .5, .25, .125)])
            trials = trials.clamp(lo, hi)
            residual = slack(trials)
            values = (residual / scale).amax(1)
            index = int(values.argmin())
            if (residual[index] <= 0).all():
                log.info("[joint-lp] LP iteration=%d worst row=%.10g", step + 1,
                         float(residual[index].max()))
                yield trials[index:index + 1]
            if values[index] < (gx / scale).max():
                x = trials[index:index + 1]
                if index == 0:
                    radius = min(1., 1.5 * radius)
            else:
                radius *= .5


@torch.no_grad()
def _bundle_candidates(model, box, spec, deadline, *, iterations=96, secant_seed=False):
    """Minimize the largest row residual over the last few affine pieces.

    ReLU phases give exact affine maps only on their own activation regions.
    We use their joint LP to propose primal points across phase boundaries.
    Neither these inequalities nor LP status may be used to prove UNSAT.
    """
    from collections import deque
    from copy import deepcopy
    from scipy.optimize import linprog

    if time.monotonic() >= deadline:
        return
    # Keep the original replay module untouched and the network on the box's
    # device. Only the small LP and its solution cross the device boundary.
    lo = box.lb.double()
    hi = box.ub.to(lo)
    if isinstance(model, torch.nn.Module):
        model = deepcopy(model).to(lo).eval()
    rhs = spec.d.flatten().to(lo)
    matrix = spec.c.reshape(len(rhs), -1).to(lo)
    log.info("[joint-lp] network=%s dtype=%s lp=highs/cpu", lo.device, lo.dtype)

    def residual(x):
        return model(x).reshape(len(x), -1) @ matrix.T - rhs

    center = (lo + hi) * .5
    outer_lo, outer_hi = lo, hi
    width = hi - lo
    pad = torch.minimum(width * .25, torch.full_like(width, 2.e-7))
    lo, hi = lo + pad, hi - pad
    n = center.numel()
    objective = np.r_[np.zeros(n), 1.]
    # Rebuild secants once at the improved incumbent. This permits a second
    # phase change before the ordinary center-based bundle attempts.
    x = center
    starts = ((0., 0.) if secant_seed else ()) + (.5, .4, .65)
    for exponent in starts:
        if time.monotonic() >= deadline:
            return
        if exponent == 0:
            seed = _secant_start(residual, outer_lo, outer_hi, x, deadline)
            if seed is None:
                continue
            x, radius, steps = seed, .25, min(iterations, 28)
            if (residual(x) <= 0).all():
                yield x.to(box.lb)
        else:
            x, radius, steps = center, .36, iterations
        scale = residual(x).flatten().abs().clamp_min(1.e-6).pow(exponent)
        cuts = deque(maxlen=12)

        def scaled(q):
            return (residual(q) + 1.e-6) / scale

        def linearize(z):
            with torch.enable_grad():
                z = z.detach().requires_grad_()
                value = scaled(z).flatten()
                jac = torch.stack([torch.autograd.grad(row, z, retain_graph=True)[0].flatten()
                                   for row in value])
            cuts.append((jac.detach(), value.detach(), z.detach()))

        linearize(x)
        for step in range(steps):
            if time.monotonic() >= deadline or radius < 1.e-6:
                break
            gx = scaled(x).flatten()
            # Truncate stale affine pieces so the incumbent remains feasible.
            rows, values, anchors = (torch.stack(group) for group in zip(*cuts))
            shifts = (x - anchors).reshape(len(cuts), -1, 1)
            intercepts = torch.minimum(values + torch.bmm(rows, shifts).squeeze(-1), gx)
            lower = torch.maximum(lo - x, -width * radius)
            upper = torch.minimum(hi - x, width * radius)
            data = torch.cat((rows.flatten(), intercepts.flatten(), lower.flatten(),
                              upper.flatten())).cpu().numpy()
            count = rows.numel()
            lhs = data[:count].reshape(-1, n)
            bounds = data[-2*n:].reshape(2, n).T
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            solution = linprog(objective, A_ub=np.column_stack((lhs, -np.ones(len(lhs)))),
                               b_ub=-data[count:-2*n], bounds=np.vstack((bounds, [-np.inf, np.inf])),
                               method="highs", options={"time_limit": remaining})
            if not solution.success or not np.isfinite(solution.x).all():
                break
            delta = torch.as_tensor(solution.x[:-1], dtype=x.dtype, device=x.device).view_as(x)
            trials = torch.cat([x + step_size * delta for step_size in (1., .5, .25, .125, .0625)])
            trials = trials.clamp(lo, hi)
            scores = scaled(trials).amax(dim=1)
            index = int(scores.argmin())
            if scores[index] < gx.max():
                x = trials[index:index + 1]
                if index == 0:
                    radius = min(.5, radius * 1.25)
                elif index >= 2:
                    radius *= .9
                if scores[index] < 0:
                    log.info("[joint-lp] affine bundle iteration=%d", step + 1)
                    yield x.to(box.lb)
                linearize(x)
            else:
                linearize(trials[:1])
                radius *= .65
