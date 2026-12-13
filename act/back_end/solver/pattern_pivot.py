"""Unscored primal recovery via local ReLU LPs. No certificate or domain cuts."""
from __future__ import annotations

import copy
from time import monotonic

import torch
from torch import nn

from act.back_end.core import Bounds
from act.back_end.solver.phase_lp import _Phase, _solve_pattern
from act.back_end.solver.primal_recovery import supports_recovery
from act.front_end.specs import OutKind
from act.pipeline.verification.act2torch import ActGraphModule
from act.util.counterexample import concrete_forward, get_concrete_model, validate_counterexamples


def _hinge_lp(linear, matrix, bias, low, high, deadline, steps=140):
    """Recover primal candidates for min g*d + sum(max(A*d+b,0)).

    Each objective in linear is one assignment of the concave terms. A
    positive hinge has the LP epigraph constraints t >= 0, t >= A*d+b.
    Thus every dual coefficient is in [0,1]. The inner minimization is a
    linear box problem. Average late minimizers to recover an interior face.
    """
    n = len(linear)
    if len(matrix) == 0:
        return torch.where(linear > 0, low, high)
    dual = linear.new_zeros(n, len(matrix))
    # A full-box range can be several orders of magnitude larger than a
    # violated constraint near the optimum. Normalize by observed slacks.
    width = torch.full_like(dual, 1e-12)
    best = torch.where(linear > 0, low, high)
    costs = linear.new_full((n,), torch.inf)
    avg = torch.zeros_like(linear)
    count = 0
    for it in range(steps):
        if it % 8 == 0 and monotonic() >= deadline:
            break
        corner = torch.where(linear + dual @ matrix > 0, low, high)
        drift = corner @ matrix.T + bias
        width = width.maximum(drift.abs())
        dual.addcdiv_(drift, width, value=.86/(it + 1)**.45).clamp_(0., 1.)
        if it in (steps//3, steps*2//3):
            avg.zero_()
            count = 0
        count += 1
        avg += corner
        if it < 8 or it % 8 == 7 or it == steps - 1:
            estimate = avg / count
            cost = (estimate*linear).sum(1) + (estimate @ matrix.T + bias).relu().sum(1)
            best = torch.where((cost < costs)[:, None], estimate, best)
            costs = costs.minimum(cost)
    return best


def _objectives(g, a, b, low, high, branches):
    """Choose concave hinge branches by exact box optimum for one sign flip."""
    if not len(a) or not branches:
        return g[None]
    linear = a + g
    floor = (linear * torch.where(linear > 0, low, high)).sum(1) + b
    best = floor.topk(min(branches, len(a)), largest=False).indices
    objectives = [g[None], linear[best]]
    if len(best) > 1:
        # Cheap one-pass coordinate minimization over the negative signs.
        # Include a second combination seeded by a different initial sign.
        for first in best[:2]:
            result = linear[first]
            for row in best:
                if row == first:
                    continue
                proposed = result + a[row]
                cost = (proposed * torch.where(proposed > 0, low, high)).sum() + b[row]
                if cost < (result * torch.where(result > 0, low, high)).sum():
                    result = proposed
            objectives.append(result[None])
    return torch.cat(objectives)


def _pivot(graph, phases, x, box, target, rival, deadline, *, limit=48, branches=8):
    """Select changing preactivations and solve LPs for their competing signs."""
    with torch.enable_grad():
        base = x.detach().requires_grad_(True)
        for p in phases:
            p.active = None
        y = graph(base).flatten(1)
        slope, *sens = torch.autograd.grad((y[0,target]-y[0,rival]), (base, *(p.y for p in phases)))
    coeff = torch.cat([s.flatten() for s in sens])
    z = torch.cat([p.z.detach().flatten() for p in phases])
    opposite = torch.where(z > 0, -1., 1.)
    endpoint = torch.where(slope > 0, box.lb, box.ub)
    graph(endpoint)
    z_end = torch.cat([p.z.flatten() for p in phases])
    # Include both kinks reached by the affine optimum and nearby concave
    # kinks that may have a better optimum even when the slope is zero.
    score = (z_end * opposite).relu() * coeff.abs()
    score += .005 * (z-z_end).abs() * coeff.abs() / (1 + z.abs() * 500)
    k = min(limit, len(z))
    neg_rank = (-coeff).relu() / (.001 + z.abs() + z_end.abs())
    near = neg_rank.topk(k//2).indices
    near = near[neg_rank[near] > 0]
    score[near] = torch.inf
    selected = score.topk(k).indices
    if monotonic() >= deadline:
        return endpoint
    # One independent copy per row extracts selected affine LP constraints.
    chunks = []
    with torch.enable_grad():
        for ids in selected.split(16):
            if monotonic() >= deadline:
                return endpoint
            copies = x.expand(len(ids), *x.shape[1:]).clone().requires_grad_(True)
            graph(copies)
            rows = torch.cat([p.z.flatten(1) for p in phases], 1)
            picked = rows.gather(1, ids[:,None])
            jac, = torch.autograd.grad(picked.sum(), copies)
            chunks.append(jac.flatten(1))
    weight = coeff[selected]
    a = torch.cat(chunks) * (opposite[selected] * weight)[:, None]
    b = -z[selected].abs() * weight
    g = slope.flatten()
    positive = weight > 0
    negative = weight < 0
    # w<0 makes w*ReLU(z) = min(0,w*z). A subset of the resulting LPs is
    # enough to propose witnesses. The omitted constants do not affect d.
    low, high = (box.lb-x).flatten(), (box.ub-x).flatten()
    objectives = _objectives(g, a[negative], b[negative], low, high, branches)
    ds = _hinge_lp(objectives, a[positive], b[positive], low, high, deadline)
    return (x + ds.reshape(-1, *x.shape[1:])).clamp(box.lb,box.ub)


@torch.no_grad()
def recover_pattern(net, box, assertion, deadline, stats, *, steps=24, limit=48, branches=8, rivals=1):
    """Return only an input satisfying the original property, never a verdict."""
    if (monotonic() >= deadline or assertion.params["kind"] != OutKind.TOP1_ROBUST
            or not supports_recovery(net, tuple(box.lb.shape[1:]))):
        return None
    target = int(torch.as_tensor(assertion.params["y_true"]).item())
    x = (box.lb+box.ub)*.5
    graph = getattr(get_concrete_model(net,x).eval(),"model",None)
    if not isinstance(graph, ActGraphModule):
        return None
    restricted = copy.copy(graph)
    restricted._modules = graph._modules.copy()
    restricted.layers = nn.ModuleDict({k:_Phase() if isinstance(m,nn.ReLU) else m
                                         for k,m in graph.layers.items()})
    phases = [m for m in restricted.layers.values() if isinstance(m,_Phase)]
    if not phases:
        return None
    pool = x
    stats['margins'], stats['lp_rounds'] = [], []
    radii = (1., 1., 1., .5, .25, 1., .5, .25, .125, 1., .25, .0625, .03125, .01, 0.)
    other_rivals = []
    for round_id, radius in enumerate(radii):
        if monotonic() >= deadline:
            break
        out = concrete_forward(net, pool)
        true = out[:,target].clone()
        out[:,target] = -torch.inf
        rival_logits, rivals_idx = out.max(1)
        gap, idx = (true - rival_logits).min(0)
        x = pool[idx].unsqueeze(0)
        rival = int(rivals_idx[idx])
        stats['margins'].append(float(gap))
        stats['rival'] = rival
        if monotonic() >= deadline:
            break
        if gap <= 0 and bool(validate_counterexamples(net, x, tolerance=0.).all()):
            return x[0].clone()
        if round_id == 0 and rivals > 1:
            other_rivals = out[0].topk(min(rivals, out.size(1)-1)).indices.tolist()[1:]
        if radius == 0:
            break
        width = radius * (box.ub-box.lb)
        local = Bounds((x-width).clamp_min(box.lb), (x+width).clamp_max(box.ub))
        start = monotonic()
        if round_id < 5:
            xs = _solve_pattern(restricted, phases, x, local, target, rival, steps, deadline)
        else:
            xs = _pivot(restricted, phases, x, local, target, rival, deadline,
                        limit=limit, branches=branches)
        stats['lp_rounds'].append(monotonic()-start)
        pool = torch.cat([x, xs, torch.lerp(x,xs,.5), torch.lerp(x,xs,.2)]).clamp(box.lb,box.ub)
    # A different rival can win behind an inactive ReLU even when its
    # current logit looks uncompetitive. Resolve its own pattern LP.
    for rival in other_rivals:
        if monotonic() >= deadline:
            break
        x = (box.lb+box.ub)*.5
        for _ in range(2):
            if monotonic() >= deadline:
                break
            xs = _pivot(restricted, phases, x, box, target, rival, deadline,
                        limit=limit, branches=branches)
            if monotonic() >= deadline:
                break
            out = concrete_forward(net, xs)
            gap, idx = (out[:,target] - out[:,rival]).min(0)
            x = xs[idx].unsqueeze(0)
            stats['margins'].append(float(gap))
            if gap <= 0 and monotonic() < deadline and bool(validate_counterexamples(net, x, tolerance=0.).all()):
                stats["rival"] = rival
                return x[0].clone()
    return None
