"""Adapt the remaining substitution split order to live parent domains.

Scores only affect the split order. Both signs remain in the search.
"""
from __future__ import annotations

from dataclasses import replace
from math import log

import torch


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
        from .affine_prefix import Prefix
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
