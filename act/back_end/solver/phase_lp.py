"""Primal recovery from Lagrangian subproblems of a fixed ReLU pattern.

This routine never proves a lower bound. Every proposed input, including
averages across infeasible LP iterates, goes through the original property.
"""
from __future__ import annotations

from time import monotonic

import torch
from torch import nn

from act.back_end.core import Bounds, Net
from act.back_end.solver.primal_recovery import replace_relus, supports_recovery
from act.front_end.specs import OutKind
from act.pipeline.verification.act2torch import ActGraphModule
from act.util.counterexample import concrete_forward, get_concrete_model, validate_counterexamples


class _Phase(nn.Module):
    """The first evaluation selects the signs for the entire linear problem."""
    active = None

    def forward(self, z):
        if self.active is None:
            self.active = z > 0
        self.z = z
        self.y = z * self.active
        return self.y

    def slack(self):
        return torch.where(self.active, self.z, -self.z).flatten(1)


def pattern_graph(net, seeds):
    graph = getattr(get_concrete_model(net, seeds).eval(), "model", None)
    if not isinstance(graph, ActGraphModule):
        return None, []
    restricted = replace_relus(graph, _Phase)
    return restricted, [layer for layer in restricted.layers.values() if isinstance(layer, _Phase)]


def best_candidate(net, pool, target):
    """Return the smallest concrete margin, retaining rival logits for pivoting."""
    logits = concrete_forward(net, pool).clone()
    true = logits[:, target].clone()
    logits[:, target] = -torch.inf
    values, rivals = logits.max(1)
    gap, index = (true - values).min(0)
    return pool[index].unsqueeze(0), int(rivals[index]), float(gap), logits


def is_witness(net, x, gap):
    return gap <= 0 and bool(validate_counterexamples(net, x, tolerance=0.).all())


def proposal_box(box, x, radius):
    """Narrow the search for candidates only. The proof box stays unchanged."""
    width = radius * (box.ub - box.lb)
    return Bounds((x - width).clamp_min(box.lb), (x + width).clamp_max(box.ub))


def candidate_pool(box, x, proposals, *, seed_first=False):
    # Preserve the tie-breaking order of the fixed and pivoted LPs.
    rows = [proposals, torch.lerp(x, proposals, .5), torch.lerp(x, proposals, .2)]
    rows.insert(0 if seed_first else len(rows), x)
    return torch.cat(rows).clamp(box.lb, box.ub)


def _solve_pattern(graph, phases, x0, box, target, rival, steps, deadline):
    # min m(x) s.t. s_i z_i(x) >= 0, l <= x <= u. With every phase fixed
    # m and z are affine. Their gradients are constant coefficient vectors.
    for layer in phases:
        layer.active = None
    with torch.enable_grad():
        x = x0.detach().requires_grad_(True)
        y = graph(x).flatten(1)
        margin = (y[:, target] - y[:, rival]).sum()
        g, *sens = torch.autograd.grad(margin, (x, *(p.y for p in phases)), retain_graph=True)
        constraints = torch.cat([p.slack() for p in phases], 1)
        # Limit sign multipliers on positive-cost ReLUs to the local cost
        # of crossing the kink. Zero is always a legal multiplier.
        weight = torch.cat([s.flatten(1) for s in sens], 1).relu()
    dual = torch.zeros_like(weight)
    low = high = constraints.detach()
    vertices = []
    for it in range(steps):
        if monotonic() >= deadline:
            break
        # Exact box LP minimizer of m(x) - dual^T (s*z)(x).
        vertex = torch.where(g > 0, box.lb, box.ub)
        # Stop this heuristic early when even the unconstrained affine
        # minimizer closes less than half the current gap. Other patterns
        # may behave differently, so still evaluate the vertex concretely.
        if it == 0 and bool(2 * (g * (x0 - vertex)).sum() < margin):
            return vertex
        vertices.append(vertex)
        if it + 1 == steps:
            break
        graph(vertex)
        slack = torch.cat([p.slack() for p in phases], 1)
        # Normalize each constraint by the range observed in this LP,
        # including the feasible starting point. A small phase violation
        # should not move its multiplier as far as a large one.
        low, high = low.minimum(slack), high.maximum(slack)
        dual.addcdiv_(slack, high - low + 1e-10, value=-.8 / (1 + it)**.5).clamp_(0, 1)
        g, = torch.autograd.grad((margin, constraints), x,
                                 (torch.ones_like(margin), -dual * weight), retain_graph=True)
    if not vertices:
        return x0
    values = torch.stack(vertices)
    return torch.cat([values.mean(0), values[-steps//2:].mean(0),
                      values[-steps//4:].mean(0), values[-2:].mean(0)])


@torch.no_grad()
def phase_candidates(net: Net, box: Bounds, seeds: torch.Tensor, target: int,
                     deadline: float, stats: dict, *, steps=24):
    """Choose a rival from the concrete model, then re-solve at improved patterns."""
    if monotonic() >= deadline:
        return None
    restricted, phases = pattern_graph(net, seeds)
    if not phases or monotonic() >= deadline:
        return None
    pool = seeds
    stats["margins"] = []
    # After the full-box solves concentrate on the best primal point.
    # The narrowed boxes are used only to propose witnesses, never for BaB.
    radii = (1., 1., 1., .5, .25, .125, .0625, .03125, .01, 0.)
    for radius in radii:
        if monotonic() >= deadline:
            break
        x, rival, gap, _ = best_candidate(net, pool, target)
        stats["margins"].append(gap)
        if monotonic() >= deadline:
            break
        if is_witness(net, x, gap):
            stats["rival"] = rival
            return x[0].clone()
        # A large residual or two stalled rounds sends the *entire*
        # original query to BaB. Neither condition is evidence of safety.
        history = stats["margins"]
        if len(history) > 1 and gap * 2 >= history[0]:
            stats["stop"] = "large_residual"
            break
        if len(history) >= 3 and gap >= history[-3]:
            stats["stop"] = "stalled"
            break
        if radius == 0. or monotonic() >= deadline:
            break
        domain = proposal_box(box, x, radius)
        lp = _solve_pattern(restricted, phases, x, domain, target, rival, steps, deadline)
        pool = candidate_pool(box, x, lp)
    return None


def recover_root(net: Net, box: Bounds, assertion, deadline: float, stats: dict):
    """Recover a feasible input from the center pattern and rival LPs."""
    if (monotonic() >= deadline or assertion.params["kind"] != OutKind.TOP1_ROBUST
            or not supports_recovery(net, tuple(box.lb.shape[1:]))):
        return None
    center = (box.lb + box.ub) / 2
    target = int(torch.as_tensor(assertion.params["y_true"]).item())
    return phase_candidates(net, box, center, target, deadline, stats)
