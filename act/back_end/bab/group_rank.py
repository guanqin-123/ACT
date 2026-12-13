"""Adapt the remaining substitution split order to live parent domains.

The scores are heuristics. They never remove sign choices or certify a
child. LaneGroup evaluates the same independent support as Prefix.trial
for a different split mask in each lane.
"""
from __future__ import annotations

from dataclasses import replace
from math import log

import torch

from .affine_basis import AffineBasis


def permute(basis, initial, depth, order):
    """Reorder a suffix shortlist, keeping all other rows unchanged."""
    end = depth + len(order)
    idx = torch.arange(len(basis.columns), device=basis.columns.device)
    idx[depth:end] = depth + order
    rows = torch.cat([idx.new_zeros(1), idx+1])
    updates = {k: getattr(basis, k).index_select(0, idx) for k in ('columns', 'slope', 'lo', 'hi')}
    for k in ('coeff', 'bias', 'roundoff'):
        value = getattr(basis, k)
        if value is not None:
            updates[k] = value.index_select(0, rows)
    return replace(basis, **updates), initial.index_select(0, idx)


def expand_signs(phases, warm, initial, count):
    """Generate every child over a short block of ranked, consecutive splits.

    The first new sign varies fastest, as in repeated binary expansion.
    Intermediate levels do no pruning or optimization. This can reduce the
    number of bound evaluations on a narrow frontier.
    """
    if count < 1 or count > len(initial) - phases.shape[1]:
        raise ValueError("invalid number of new signs")
    n = len(phases)
    k = phases.shape[1]
    group = torch.arange(1 << count, device=phases.device)
    shift = torch.arange(count, device=phases.device)
    patterns = ((group[:, None] >> shift) & 1)
    beta = initial[k:k+count].gather(1, patterns.T).T
    children = torch.cat((phases.repeat(len(group), 1), patterns.bool().repeat_interleave(n, dim=0)), 1)
    padded = torch.cat((warm.repeat(len(group), 1), beta.repeat_interleave(n, dim=0)), 1)
    return children, padded


def _marginal(basis, phases, warm, width, steps, reserve=0):
    """Estimate both sign gains with the earlier split pattern fixed.

    If prior preactivations z have coefficient matrix R on their residuals,
    then q = warm + (h + qR)D with D = diag(phase - slope).  A new multiplier p
    changes q by p*g, where g = (candidate_row + gR)D. Two fixed-point sweeps
    approximate g and q for scoring, which never participates in pruning.
    """
    depth = phases.shape[1]
    end = depth + width
    show = slice(depth, end)
    selected, target = basis.columns[:depth], basis.columns[show]
    h = basis.coeff[0, selected]
    prev = basis.coeff[1:depth+1]
    cand = basis.coeff[depth+1:end+1]
    R = prev[:, selected]
    Rj = cand[:, selected]
    sign = phases.to(h) - basis.slope[:depth]
    q = warm + h * sign
    g = Rj * sign[:, None, :]
    for _ in range(2):
        q = warm + (h + q @ R) * sign
        g = (Rj + g @ R) * sign[:, None, :]
    d = basis.coeff[0] + q @ prev
    h_j = d[:, target]
    middle = (basis.lower + basis.upper) * .5
    radius = (basis.upper - basis.lower) * .5
    middle[selected], radius[selected] = 0., 0.
    a = cand + g @ prev
    c = basis.bias[depth+1:end+1] + g @ basis.bias[1:depth+1] + a @ middle
    a = a * radius
    d = d * radius
    base = d.abs().sum(1, keepdim=True) - h_j * middle[target] + d[:, target].abs()
    if reserve:
        from .substitution import Prefix
        from .tight_dual import ColumnCut

        # Hold the parent's cut matrix fixed for both signs. The candidate
        # residual becomes assigned, so take its budget out of the cut.
        root = Prefix.make(basis, depth)
        cut = ColumnCut.make(basis, depth, reserve)
        free = torch.ones_like(radius, dtype=torch.bool)
        free[selected] = False
        position = free.long().cumsum(0)[target]-1
        base -= cut.improvement(root, phases, d[:, free])[:,None]
        codes = phases.repeat_interleave(width, dim=0)
    gains, offsets = [], []
    for on, endpoint in enumerate((basis.lo[show], basis.hi[show])):
        shift = (on - basis.slope[show]) * h_j
        lo, hi = -4 * h_j.abs(), 4 * h_j.abs()
        for _ in range(steps):
            p = (lo + hi) * .5
            ds = c - ((d[:, None, :] + p[..., None]*a).sign() * a).sum(2)
            ds -= torch.where((shift - p)*endpoint < 0, endpoint, 0.)
            lo, hi = torch.where(ds > 0, p, lo), torch.where(ds > 0, hi, p)
        p = (lo + hi) * .5 if steps else shift
        reduced = d[:, None, :] + p[..., None]*a
        gain = base - reduced.abs().sum(2) + p*c + ((shift-p)*endpoint).clamp_max(0)
        if reserve:
            rows = reduced[...,free].flatten(0,1)
            rows.scatter_(1, position.repeat(len(phases))[:,None], 0.)
            gain += cut.improvement(root, codes, rows).view_as(gain)
        gains.append(gain)
        offsets.append(p - shift)
    return torch.stack(gains, -1), torch.stack(offsets, -1)


@torch.no_grad()
def rerank(basis: AffineBasis, initial: torch.Tensor, phases, warm, values,
           *, width=48, sample=4, steps=7, blend=.1, update=False, worst=False, reserve=0):
    depth = phases.shape[1]
    width = min(width, len(basis.columns) - depth)
    if width < 2 or not len(phases) or sample < 1:
        return basis, initial
    n = min(sample, len(phases))
    # Include difficult signs even when a large fraction of the batch lies
    # near the threshold and would probably be pruned by any split.
    if worst:
        idx = values.topk(n, largest=False).indices
    else:
        idx = values.argsort()[torch.arange(n, device=values.device) * len(values) // n]
    gains, offsets = _marginal(basis, phases[idx], warm[idx], width, steps, reserve)
    smaller, larger = gains.amin(-1), gains.amax(-1)
    if blend < 0:
        rate = -blend / larger.amax(1, keepdim=True).clamp_min(1e-12)
        score = -(torch.exp(-rate * smaller) + torch.exp(-rate * larger))
    else:
        score = smaller + blend * larger
    priority = score.mean(0)
    priority = torch.where(priority.isfinite(), priority, -torch.inf)
    order = priority.argsort(descending=True, stable=True)
    if update:
        initial = initial.clone()
        proposed = offsets.mean(0)
        sl = slice(depth, depth+width)
        initial[sl] = torch.where(proposed.isfinite(), proposed, initial[sl])
    return permute(basis, initial, depth, order)


class LaneGroup:
    """A common pool of residuals whose split positions can differ by lane.

    Unassigned residuals use their independent box [0, upper] with q=0.
    As a result the support matches reordering the basis and building one
    Prefix per lane. Reordering is expensive when the input has many columns.
    """

    def __init__(self, basis, initial, width, blend=.3, guide=1., reserve=0,
                 *, rebalance=0, cut_score=0):
        from .substitution import Prefix

        width = min(len(basis.columns), width)
        self.prefix = Prefix.make(basis, width)
        self.priority = initial[:width]
        self.upper = basis.upper[basis.columns[:width]]
        self.blend, self.guide = blend, guide
        # Each child bound is concave in its own multiplier. Approximate its
        # shift at the inherited multiplier by p times the change in z.
        empty = initial.new_empty((1, 0))
        self.root_gain = _marginal(basis, empty.bool(), empty, width, 14, cut_score)[0][0]
        h = self.prefix.selected[0]
        a = self.prefix.slope
        self.p = self.priority + torch.stack((-a*h, (1-a)*h), 1)
        self.root_z = self._free_z(self.prefix.matrix[0:1], h[None],
                                   empty.new_zeros((1,width), dtype=torch.bool))
        self.cut = None
        self.rebalance = rebalance
        if reserve:
            from .tight_dual import ColumnCut

            self.cut = ColumnCut.make(basis, 0, reserve)
            self.root = Prefix.make(basis, 0)
            self.pool = basis.columns[:width]
            free = torch.ones_like(basis.lower, dtype=torch.bool)
            free[self.pool] = False
            self.free = torch.where(free)[0]

    def _improvement(self, split, q):
        # Charge only genuine free-coordinate slack. Assigned residuals
        # remain at full width inside the cut, but with zero budget. This
        # allows a single read-only cut matrix for every lane and depth.
        p = self.prefix
        weights = p.selected[0] + q @ p.selected[1:]
        row = q.new_empty(len(q), self.root.matrix.shape[1])
        row[:, self.free] = p.matrix[0] + q @ p.matrix[1:]
        row[:, self.pool] = (weights * (.5 * self.upper)).masked_fill(split, 0.)
        if self.rebalance:
            return self.cut.rebalance(self.root, split[:, :0], row, self.rebalance)
        return self.cut.improvement(self.root, split[:, :0], row)

    def _free_z(self, reduced, weights, split):
        p = self.prefix
        residual = self.upper * ((weights < 0) & ~split)
        return p.bias[1:] - reduced.sign() @ p.matrix[1:].T + residual @ p.selected[1:].T

    def choose(self, split, z):
        gain = self.root_gain + self.guide * (z - self.root_z)[..., None] * self.p
        gain = gain.clamp_min(0)
        smaller, larger = gain.amin(-1), gain.amax(-1)
        if self.blend < 0:
            rate = -self.blend / larger.masked_fill(split, 0).amax(1, keepdim=True).clamp_min(1e-12)
            score = -(torch.exp(-rate*smaller) + torch.exp(-rate*larger))
        else:
            score = smaller + self.blend*larger
        score = torch.where(score.isfinite(), score, torch.finfo(score.dtype).min)
        return score.masked_fill(split, -torch.inf).argmax(1)

    def children(self, split, phases, warm, z):
        """Both children inherit all previous decisions, including their warm starts."""
        j = self.choose(split, z)
        rows = torch.arange(2*len(j), device=j.device)
        on = rows >= len(j)
        index = j.repeat(2)
        split, phases, warm = (x.repeat(2,1) for x in (split, phases, warm))
        split[rows, index] = True
        phases[rows, index] = on
        warm[rows, index] = self.priority[index, on.long()]
        return split, phases, warm, j

    def trial(self, split, phases, warm, iterations, step_scale=.45):
        """Evaluate the exact independent-box support at every trial multiplier."""
        p = self.prefix
        a = (phases.to(warm.dtype) - p.slope) * split
        h, cross = p.selected[0], p.selected[1:]
        lo = torch.where(phases, 0., p.lo)
        hi = torch.where(phases, p.hi, 0.)
        end = torch.where(phases, hi, lo)
        warm = warm.masked_fill(~split, 0.)
        q = warm + a*h
        for step in range(iterations+1):
            for _ in range(2):
                q = warm + a * (h + q @ cross)
            weights = h + q @ cross
            reduced = p.matrix[0] + q @ p.matrix[1:]
            support = torch.where(split, (a * weights - q) * end, weights * self.upper)
            bound = (p.bias[0] + (q * p.bias[1:]).sum(1) + support.clamp_max(0).sum(1)
                     - reduced.abs().sum(1) - (p.roundoff[0] + q.abs() @ p.roundoff[1:]))
            if not step:
                best, value, best_q = warm, bound, q
            else:
                better = torch.isfinite(bound) & (bound > value)
                best = torch.where(better[:, None], warm, best)
                if self.cut is not None:
                    best_q = torch.where(better[:, None], q, best_q)
                value = torch.where(better, bound, value)
                if step == iterations:
                    break
            free = self._free_z(reduced, weights, split)
            z = free
            for _ in range(2):
                z = free + (a * z) @ cross.T
            if not step:
                guide_z = z
            if step < iterations:
                rate = step_scale / (step+1)**.5 * weights.abs() / (p.hi-p.lo)
                proposal = (warm + rate * (z-hi)).clamp_min(0) + (warm + rate * (z-lo)).clamp_max(0)
                proposal = proposal.masked_fill(~split, 0.)
                q = q + (proposal - warm)
                warm = proposal
        if self.cut is not None:
            value = value + self._improvement(split, best_q)
        return value, best, guide_z


def cost_order(gains, gap, horizon):
    """Rank by a forecast of open nodes over a short sequence of splits.

    Model the two gains at each split as additive and independent. For
    positive t, a path with cumulative gain below gap contributes at least
    one to exp(t * (gap - cumulative_gain)). Summing over all paths at a
    depth factors into one two-term sum per candidate. Sort those factors
    for each t, then choose the t with the smallest predicted total work.
    The model is heuristic and never used as a lower bound.
    """
    if not len(gains):
        return gains.new_empty(0, dtype=torch.long)
    gains = torch.where(gains.isfinite(), gains.clamp_min(0), 0.)
    factors = torch.logspace(-1, 2, 33, device=gains.device, dtype=gains.dtype)
    factors = factors / gains.max().clamp_min(1e-12)
    terms = torch.logsumexp(-factors[:, None, None] * gains, dim=2)
    ordered, idx = terms.sort(dim=1, stable=True)
    depth = min(horizon, len(gains))
    paths = ordered[:, :depth].cumsum(1) + (factors * gap.clamp_min(0))[:, None]
    complete = torch.arange(1, depth+1, device=gains.device, dtype=gains.dtype) * log(2)
    work = torch.logsumexp(torch.minimum(complete, paths), dim=1)
    return idx.index_select(0, work.argmin().reshape(1))[0]


@torch.no_grad()
def rank_root(basis, initial, blend=.3, *, reserve=0, horizon=0, rounds=0, limit=None):
    """Rescore initial split multipliers without another bisection.

    Optional cut scoring predicts the change in the remaining support at
    both child optimizers. This is a ranking estimate only. A parent with no
    splits gives a common reference, and the new split column contributes
    zero to the cut because it already appears in the child support.

    A nonzero horizon enables the open-node forecast, assuming a zero
    objective threshold. The default uses a weighted sum of the gains.
    """
    count = len(basis.columns) if limit is None else min(limit, len(basis.columns))
    if count < 2:
        return basis, initial
    columns = basis.columns[:count]
    middle = (basis.lower+basis.upper)*.5
    radius = (basis.upper-basis.lower)*.5
    h = basis.coeff[0, columns]
    d = basis.coeff[0] * radius
    a = basis.coeff[1:count+1] * radius
    c = basis.bias[1:count+1] + basis.coeff[1:count+1] @ middle
    base = d.abs().sum() - h*middle[columns] + d[columns].abs()
    gap = d.abs().sum() - basis.bias[0] - basis.coeff[0] @ middle
    if reserve:
        from .substitution import Prefix
        from .tight_dual import ColumnCut
        cut = ColumnCut.make(basis, 0, reserve)
        root = Prefix.make(basis, 0)
        empty = initial.new_empty((len(h),0), dtype=torch.bool)

        def correction(phases, reduced):
            if rounds:
                return cut.rebalance(root, phases, reduced, rounds)
            return cut.improvement(root, phases, reduced)

        lift = correction(empty[:1], d[None])[0]
        base -= lift
        gap -= lift
    gains = []
    for sign, endpoint in enumerate((basis.lo[:count], basis.hi[:count])):
        q = initial[:count,sign] + (sign-basis.slope[:count]) * h
        reduced = d + q[:,None] * a
        gain = (base - reduced.abs().sum(1) + q*c
                + (-initial[:count,sign]*endpoint).clamp_max(0))
        if reserve:
            reduced.scatter_(1, columns[:,None], 0.)
            gain += correction(empty, reduced)
        gains.append(gain)
    if horizon:
        return permute(basis, initial, 0, cost_order(torch.stack(gains, 1), gap, horizon))
    minimum, maximum = torch.minimum(*gains), torch.maximum(*gains)
    priority = minimum + blend * maximum
    priority = torch.where(priority.isfinite(), priority, -torch.inf)
    return permute(basis, initial, 0, priority.argsort(descending=True, stable=True))


@torch.no_grad()
def price_children(basis, initial, phases, warm, values, *, width=24, sample=2,
                   reserve=440, horizon=16, steps=2, rounds=1):
    """Estimate future split cost under the shifted cut on sampled parents.

    One shared matrix represents all candidates and both signs. Every row
    assigns exactly one new sign or none for the parent reference. Unassigned
    candidates have zero multiplier, and their endpoint is the one attaining
    their full independent residual width. These provisional rows are for
    ranking only. They cannot prune children or change the inherited dual.
    """
    from .substitution import Prefix
    from .tight_dual import ColumnCut

    n = phases.shape[1]
    k = min(width, len(initial)-n)
    sample = min(sample, len(phases))
    if k < 2 or not sample:
        return basis, initial
    p = Prefix.make(basis, n+k)
    cut = ColumnCut.make(basis, n+k, reserve)
    device = phases.device
    pick = torch.arange(sample, device=device)*len(phases)//sample
    idx = values.argsort()[pick]
    stride = 2*k + 1
    off = torch.arange(2*k, device=device)
    j = off % k
    on = off >= k
    wide_sign = -p.slope[n:] * p.lo[n:] < (1-p.slope[n:])*p.hi[n:]
    signs = wide_sign.expand(stride,-1).clone()
    signs[off+1,j] = on
    assigned = torch.zeros_like(signs)
    assigned[off+1,j] = True
    shifts = warm.new_zeros((stride,k))
    shifts[off+1,j] = initial[n+j,on.long()]
    codes = torch.cat((phases[idx].repeat_interleave(stride, dim=0), signs.repeat(sample,1)), 1)
    start = torch.cat((warm[idx].repeat_interleave(stride, dim=0), shifts.repeat(sample,1)), 1)
    a = codes.to(start.dtype) - p.slope
    a[:,n:] *= assigned.repeat(sample,1)
    h, cross = p.selected[0], p.selected[1:]
    q = start + a*h
    for _ in range(2):
        q = start + a*(h + q @ cross)
    score = cut.shifted(p, codes, q, steps=steps, rounds=rounds, damping=1., beta=False)
    score = score.view(sample,stride)
    gains = (score[:,1:]-score[:,:1]).view(sample,2,k).transpose(1,2)
    order = cost_order(gains.mean(0), -values[idx].mean(), horizon)
    return permute(basis, initial, n, order)
