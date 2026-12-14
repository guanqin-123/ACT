"""Recover feasible inputs from sign constraints below max-pooling layers.

This is a primal solver. A local phase change can affect other signs, so
each candidate needs concrete validation and the original witness checks.
"""
from __future__ import annotations

from time import monotonic
import logging

import torch
import torch.nn.functional as F

from act.back_end.layer_schema import LayerKind as K
from act.util.counterexample import validate_counterexamples

log = logging.getLogger(__name__)


def _sign(t):
    return t.ge(0).to(t.dtype).mul_(2.).sub_(1.)


def _class_gap(logits, target):
    """A pivot for one rival may already violate a different top-1 constraint."""
    values, labels = logits.topk(2, dim=1)
    other = torch.where(labels[:, 0] == target, values[:, 1], values[:, 0])
    return logits[:, target] - other


def _rivals(logits, target):
    # Stable ordering keeps the previous argmax choice first, including ties.
    order = logits[0].argsort(descending=True, stable=True)
    return order[order != target][:8].tolist()


def _phase_inputs(x, lo, hi, weight, offset, active, positions, *, factor=1.):
    """Solve the single-row box LP for each adjacent first-layer sign.

    For a fixed max-pool winner, the best displacement for a given infinity
    radius saturates each coordinate in the beneficial direction. Bisection
    finds the smallest feasible radius. A new winner is allowed on replay.
    """
    pre, pool_ids = F.max_pool2d(F.conv2d(x, weight), 2, return_indices=True)
    current = (pre - offset)[active][:, None]
    rows = positions[pool_ids[active]]
    filt = weight.flatten(1)[active[1]]
    direction = -_sign(current) * filt.sign()
    values = x.flatten()[rows]
    room = torch.where(direction > 0, hi.flatten()[rows] - values, values - lo.flatten()[rows])
    if factor is None:
        # The full linear optimum also handles zero filter coefficients.
        goals = torch.where(direction > 0, hi.flatten()[rows], lo.flatten()[rows])
        proposals = x.flatten().expand(len(rows), -1).clone()
        proposals.scatter_(1, rows, goals)
        return proposals.reshape(len(rows), *x.shape[1:]).clamp(lo, hi)
    lower = torch.zeros_like(current)
    upper = room.amax(1, keepdim=True)
    for _ in range(12):
        mid = (lower + upper) * .5
        feasible = (room.minimum(mid) * filt.abs()).sum(1, keepdim=True) >= current.abs() + .16
        lower, upper = torch.where(feasible, lower, mid), torch.where(feasible, mid, upper)
    proposals = x.flatten().expand(len(rows), -1).clone()
    proposals.scatter_(1, rows, values + direction * (upper * factor).minimum(room))
    return proposals.reshape(len(rows), *x.shape[1:]).clamp(lo, hi)


@torch.no_grad()
def recover_pooled(net, box, target, deadline):
    if monotonic() >= deadline:
        return None
    # Only a sequential chain with two pooled convolutional sign stages,
    # one unpooled stage and a binary dense head has this local model.
    layers = net.layers
    pooled_end = len(layers) == 39
    shift = 3 if pooled_end else 0
    if (len(layers) not in (36, 39) or any(net.preds[b.id] != [a.id] for a, b in zip(layers, layers[1:]))
            or [j for j, l in enumerate(layers) if l.kind == K.CONV2D] != [3, 12, 21]
            or [j for j, l in enumerate(layers) if l.kind == K.MAXPOOL2D] != ([4, 13, 22] if pooled_end else [4, 13])
            or [j for j, l in enumerate(layers) if l.kind == K.DENSE] != [27 + shift, 33 + shift]
            or [j for j, l in enumerate(layers) if l.kind == K.SIGN] != [8, 10, 17, 19, 24 + shift, 26 + shift, 30 + shift, 32 + shift]):
        return None
    p = [layer.params for layer in layers]
    f, g, h, w, z = [p[j]["weight"] for j in (3, 12, 21, 27 + shift, 33 + shift)]
    if box.lb.numel() > 16384 or any(not bool((p[j]["a"] > 0).all()) for j in (5, 14, 28 + shift)):
        return None
    u, v, m = [(-p[j + 1]["c"] / p[j]["a"]).reshape(p[j]["input_shape"]) for j in (5, 14, 28 + shift)]
    if pooled_end:
        last = (-p[24]["c"] / p[23]["a"]).reshape(p[23]["input_shape"])
    lo, hi = (a.permute(0, 3, 1, 2).contiguous() for a in (box.lb, box.ub))
    x = (lo + hi) * .5
    raw = F.conv2d(x, f)
    width = F.conv2d((hi - lo) * .5, f.abs())
    lower = F.max_pool2d(raw - width, 2) - u
    upper = F.max_pool2d(raw + width, 2) - u
    uncertain = (lower < 0) & (upper >= 0)
    if not bool(uncertain.any()):
        return None
    pixel_ids = torch.arange(x.numel(), device=x.device, dtype=x.dtype).view_as(x)
    positions = F.unfold(pixel_ids, f.shape[-2:])[0].T.long()

    def forward(q, slopes=None):
        # Clipping is only a local objective for the box LP. All scoring uses
        # the discrete sign chain, and acceptance always uses the original net.
        def phase(value, idx):
            if slopes is None:
                return _sign(value)
            return (value / slopes[idx]).clamp(-1., 1.)

        a = F.max_pool2d(F.conv2d(q, f), 2) - u
        b = F.max_pool2d(F.conv2d(phase(a, 0), g), 2) - v
        c = F.conv2d(phase(b, 1), h, p[21].get("bias"))
        if pooled_end:
            c = F.max_pool2d(c, 2) - last
        c = phase(c, 2).permute(0, 2, 3, 1).flatten(1)
        d = c @ w.T - m
        return phase(d, 3) @ z.T, d

    logits, _ = forward(x)
    rivals = _rivals(logits, target)
    if not rivals:
        return None
    # Use small batches of adjacent phases first. The original enumeration
    # remains useful for boxes with very few ambiguous sign constraints.
    count = int(uncertain.sum())
    if count > 512:
        seeds = []
        for rank, rival in enumerate(rivals):
            if monotonic() >= deadline:
                return None
            trial = _wide_phases(net, box, target, rival, x, lo, hi, f, u, uncertain,
                                 positions, z[target] - z[rival], forward, deadline,
                                 broaden=rank > 0, seeds=seeds)
            if trial is not None:
                return trial
        if not seeds or monotonic() >= deadline:
            return None
        return _phase_frontier(net, box, target, seeds, lo, hi, f, u, uncertain,
                               positions, z, forward, deadline)
    rival = rivals[0]
    diff = z[target] - z[rival]
    best = float("inf")
    incumbent = x
    for width_ratio, scale in ((.72, .4), (.55, .15), (1., .65), (.35, .05)):
        active = (uncertain & ((F.max_pool2d(raw, 2) - u).abs() <=
                  width_ratio * (upper - lower) * .5)).nonzero(as_tuple=True)
        if not len(active[0]):
            continue
        frontier = incumbent
        previous = []
        for step in range(260):
            if monotonic() >= deadline:
                return None
            base = frontier[0]
            candidates = torch.cat([_phase_inputs(q[None], lo, hi, f, u, active, positions)
                                    for q in frontier])
            parts = [forward(part) for part in candidates.split(256)]
            pred, hidden = (torch.cat(t) for t in zip(*parts))
            gap = pred[:, target] - pred[:, rival]
            # A bounded linear relaxation breaks ties among discrete margins.
            score = gap + scale * ((hidden / 60.).clamp(-1., 1.) @ diff)
            if float(gap.min()) < best:
                best = float(gap.min())
                incumbent = candidates[gap.argmin()][None].clone()
                log.info("[pooled-sign] pivot=%d rival=%d gap=%g", step, rival, best)
            all_gaps = _class_gap(pred, target)
            if (all_gaps <= 0).any():
                trial = _validated(net, box, candidates, all_gaps)
                if trial is not None:
                    return trial
            if previous:
                blocked = (score[:, None] - torch.cat(previous)[None]).abs().amin(1) < 1.e-4
                score[blocked] = torch.inf
            # Retain distinct phase objectives to avoid revisiting an identical
            # dense suffix through different moves in the input layer.
            ranked, order = score.sort()
            keep = torch.cat((ranked.new_ones(1, dtype=torch.bool), ranked.diff() > 1.e-4))
            take = order[keep & ranked.isfinite()][:3]
            if not len(take):
                break
            frontier = candidates[take]
            if step % 3 == 0:
                # Several nearby sign inequalities can depend on separate
                # patches. Combine their solutions and check the joint pattern.
                leader = candidates[:len(active[0])]
                top = score[:len(leader)].topk(min(12, len(leader)), largest=False).indices
                delta = (leader[top] - base).cumsum(0)
                joint = (base + delta).clamp(lo, hi)
                out, hidden = forward(joint)
                joint_gap = _class_gap(out, target)
                if (joint_gap <= 0).any():
                    trial = _validated(net, box, joint, joint_gap)
                    if trial is not None:
                        return trial
                costs = out[:, target] - out[:, rival] + scale * ((hidden / 60.).clamp(-1., 1.) @ diff)
                if float(costs.min()) < float(score[take[-1]]):
                    frontier[-1] = joint[costs.argmin()]
            previous = previous[-32:] + [score[take]]
    return None


def _validated(net, box, candidates, gap):
    # Keep an interior point where possible. Rounding a box endpoint for
    # serialization can otherwise change a discontinuous sign decision.
    lo = torch.nextafter(box.lb, box.ub)
    hi = torch.nextafter(box.ub, box.lb)
    narrow = lo > hi
    lo, hi = torch.where(narrow, box.lb, lo), torch.where(narrow, box.ub, hi)
    for idx in gap.argsort()[:8]:
        if gap[idx] > 0:
            break
        row = candidates[idx][None].permute(0, 2, 3, 1).contiguous()
        trial = row.clamp(lo, hi)
        if bool(validate_counterexamples(net, trial, box=box, tolerance=0.).all()):
            return trial
    return None


@torch.no_grad()
def _wide_phases(net, box, target, rival, center, lo, hi, f, u, uncertain,
                 positions, diff, forward, deadline, *, broaden=False, seeds=None):
    """Use bounded batches when enumerating every uncertain sign is too large.

    First solve linear objectives on the box for several clipped phase scales.
    Then refine the best feasible point using small sets of adjacent sign
    constraints. Neither the surrogate nor a failed search can prove safety.
    """
    widths = center.new_tensor(((5, 4, 4, 8), (15, 6, 6, 10), (40, 8, 8, 18),
                                (20, 18, 18, 30), (80, 12, 12, 25), (25, 5, 5, 40),
                                (10, 10, 30, 30), (25, 10, 10, 45)))
    slopes = [col.reshape(-1, 1, 1, 1) if i < 3 else col.reshape(-1, 1)
              for i, col in enumerate(widths.T)]
    x = center.repeat(len(widths), 1, 1, 1)
    best, incumbent = float('inf'), center
    for step in range(64):
        if monotonic() >= deadline:
            return None
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            out, _ = forward(x, slopes)
            coeff, = torch.autograd.grad((out[:, target] - out[:, rival]).sum(), x)
        vertex = torch.where(coeff < 0, hi, torch.where(coeff > 0, lo, x))
        x = ((x * step + 2 * vertex) / (step + 2)).clamp(lo, hi)
        exact, _ = forward(x)
        gap = exact[:, target] - exact[:, rival]
        value, index = gap.min(0)
        if float(value) < best:
            best, incumbent = float(value), x[index][None].clone()
        all_gaps = _class_gap(exact, target)
        if (all_gaps <= 0).any():
            trial = _validated(net, box, x, all_gaps)
            if trial is not None:
                return trial
    log.info("[pooled-sign] box LP gap=%g, rival=%d, device=%s", best, rival, center.device)
    x = incumbent
    if seeds is not None:
        seeds.append(incumbent)
    strongest = None
    active = uncertain.nonzero(as_tuple=True)
    history = []
    offsets = torch.arange(128, device=x.device)
    for step in range(110):
        if monotonic() >= deadline:
            return strongest
        distance = (F.max_pool2d(F.conv2d(x, f), 2) - u)[active].abs()
        # Keep the first pass near the closest thresholds. Subsequent passes
        # alternate those and a sweep through the rest at the same batch size.
        if broaden and step % 2:
            indices = (offsets + 128 * (step // 2)) % len(distance)
        else:
            indices = (offsets + 43 * step) % min(len(distance), 800)
        nearest = distance.argsort()[indices]
        subset = tuple(index[nearest] for index in active)
        candidates = _phase_inputs(x, lo, hi, f, u, subset, positions,
                                    factor=(None, 1., 2., 4.)[step % 4])
        def evaluate(points):
            scores, hidden = forward(points)
            cost = scores[:, target] - scores[:, rival] + .4 * ((hidden / 60.).clamp(-1., 1.) @ diff)
            return _class_gap(scores, target), cost

        gap, cost = evaluate(candidates)
        if history:
            repeated = (cost[:, None] - torch.stack(history)[None]).abs().amin(1) < 1.e-4
            cost[repeated] = torch.inf
        leaders = candidates[cost.topk(16, largest=False).indices]
        combined = (x + (leaders - x).cumsum(0)).clamp(lo, hi)
        joint_gap, joint_cost = evaluate(combined)
        candidates = torch.cat((candidates, combined))
        gap = torch.cat((gap, joint_gap))
        cost = torch.cat((cost, joint_cost))
        # A single sign can change at an exported-model threshold. Retain
        # the strongest feasible candidate while crossing neighboring phases.
        gap_min = float(gap.min())
        if seeds is not None and gap_min < best and gap_min > 0.:
            best = gap_min
            seeds[-1] = candidates[gap.argmin()][None].clone()
        if gap_min <= 0 and (strongest is None or gap_min < best):
            trial = _validated(net, box, candidates, gap)
            if trial is not None:
                best, strongest = gap_min, trial
                log.info("[pooled-sign] pivot=%d gap=%g rival=%d", step, best, rival)
                if best <= -16.:
                    return strongest
        if not bool(cost.isfinite().any()):
            break
        x = candidates[cost.argmin()][None].clone()
        history.append(cost.min())
    return strongest


def _distinct_costs(scores, limit):
    """Avoid spending multiple frontier slots on the same suffix objective."""
    ranked, order = scores.sort(stable=True)
    first = torch.ones_like(ranked, dtype=torch.bool)
    first[1:] = ranked.diff() > 1.e-5
    return order[first & ranked.isfinite()][:limit]


@torch.no_grad()
def _phase_frontier(net, box, target, seeds, lo, hi, f, u, uncertain,
                    positions, z, forward, deadline):
    """Explore neighboring pooled phases, changing rivals as the logits change.

    The linear subproblems constrain one first-layer sign at a time. Their
    solutions can cross other thresholds. Neither ranking nor exhausted
    search provides a certificate. Acceptance always requires replay.
    """
    if monotonic() >= deadline:
        return None
    active = uncertain.nonzero(as_tuple=True)
    size = min(192, len(active[0]))
    if not size:
        return None
    offsets = torch.arange(size, device=lo.device)

    def evaluate(points, width=48.):
        logits, hidden = forward(points)
        gap = _class_gap(logits, target)
        # Use support of the last dense layer under a clipped approximation
        # only to break ties between discrete rival margins.
        logits[:, target] = -torch.inf
        rival = logits.argmax(1)
        tie = ((hidden / width).clamp(-1., 1.) * (z[target] - z[rival])).sum(1)
        return gap, gap + tie.clamp(-512., 512.) / 1024.

    frontier = torch.cat(seeds)
    gap, cost = evaluate(frontier)
    best = float(gap.min())
    incumbent = frontier[gap.argmin()][None].clone()
    frontier = frontier[_distinct_costs(cost, 3)]
    history = []
    # Restart from the best feasible point with a different tie-breaker.
    # This matters for discrete logits with wide plateaus.
    widths = (48., 12., 32., 8., 80., 20.)
    for step in range(768 * len(widths)):
        if not len(frontier) or monotonic() >= deadline:
            break
        phase = step // 768
        if step and step % 768 == 0:
            frontier = torch.cat((incumbent, frontier[:2]))
            history.clear()
        candidates = []
        for i, parent in enumerate(frontier.split(1)):
            if monotonic() >= deadline:
                return None
            dist = (F.max_pool2d(F.conv2d(parent, f), 2) - u)[active].abs()
            order = dist.argsort()
            # Alternate close thresholds with a complete cyclic sweep.
            offset = step * size // 2 if (step + i) % 2 else phase * 41
            indices = order[(offsets + offset) % len(order)]
            chosen = tuple(col[indices] for col in active)
            moves = _phase_inputs(parent, lo, hi, f, u, chosen, positions,
                                  factor=(1., None, 2., 4.)[(step + i) % 4])
            candidates.append(moves)
        points = torch.cat(candidates)
        gap, cost = evaluate(points, widths[phase])
        reduced = float(gap.min())
        if reduced < best:
            best = reduced
            incumbent = points[gap.argmin()][None].clone()
            log.info("[pooled-sign] frontier step=%d gap=%g", step, best)
        if reduced <= 0.:
            witness = _validated(net, box, points, gap)
            if witness is not None:
                return witness
        if history:
            repeated = (cost[:, None] - torch.cat(history)[None]).abs().amin(1) < 1.e-5
            cost[repeated] = torch.inf
        selected = _distinct_costs(cost, 3)
        if not len(selected):
            history.clear()
            continue
        frontier = points[selected]
        history = history[-24:] + [cost[selected]]
    log.info("[pooled-sign] frontier ended, best discrete gap=%g", best)
    return None
