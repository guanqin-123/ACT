"""Distribute the FP64 column budget over two endpoint contractions."""
from __future__ import annotations

import torch


def layered_prices(c, ops, u, w, eta, left, right, base, free, previous, allowance):
    """Bound the current signed box. Previous discounts only propose prices.

    On column i write s=sign(free_i), and x_i in [-1,1]. For preactivation
    matrix M, paying a fraction g_i of a pair of endpoint prices pl, pr
    costs at most g_i D_i (1+s x_i), where

        D_i = sum_j max(-pl_j M_ji s, pr_j M_ji s).

    It reduces the two row losses by pl*(shrink-move), pr*(shrink+move),
    with move=M(g*s), shrink=abs(M)g. At a zero coefficient take g=0.
    The first pass uses the entire row prices on well-funded columns.
    The second spends only the unused fraction on the endpoints still
    limiting the bound. The aggregate allocation on every edge is at
    most its original price because g1+g2<=1 and pl<=left, pr<=right.
    Subtract the full payment AND the support of any leftover coefficient.
    No parent allocation is used to discharge a current cost.
    """
    n = len(c.target)
    mid, rad = c.bias, c.width + c.guard
    eps = torch.finfo(u.dtype).eps
    pad = 32 * eps * (n + 8)
    sign = free.sign()

    def spend(l, r, budget, available=None):
        demand = (.5 + pad) * ops.forward(l + r, absolute=True)
        demand += ops.forward(.5 * (r - l)) * sign
        demand = demand.clamp_min(0.)
        g = (budget.abs() / demand.clamp_min(1.e-30)).clamp(0., 1.)
        # A smooth priority for columns near saturation. All allocations
        # are checked by charging their actual demand below.
        g = g.square().square() if available is None else torch.minimum(g, available)
        factor = sign * g
        return (factor, demand * factor, ops.reverse(factor),
                ops.reverse(factor.abs(), absolute=True))

    old_move, old_shrink = previous
    first, paid1, move1, shrink1 = spend(left, right, free)
    low = left * (rad - mid) - left * (shrink1 - move1).clamp_min(0.)
    high = right * (rad + mid) - right * (shrink1 + move1).clamp_min(0.)
    cap = torch.maximum(-left * c.lo, right * c.hi)
    off = (old_shrink - old_move - shrink1 + move1).clamp_min(0.)
    on = (old_shrink + old_move - shrink1 - move1).clamp_min(0.)
    hint = torch.maximum(low - left * off, high - right * on).clamp_min(0.)
    pl = torch.minimum(left, (low - hint).clamp_min(0.) / off.clamp_min(1.e-30))
    pr = torch.minimum(right, (high - hint).clamp_min(0.) / on.clamp_min(1.e-30))
    pl, pr = pl * (hint < cap), pr * (hint < cap)
    second, paid2, move2, shrink2 = spend(pl, pr, free - paid1, 1. - first.abs())
    low = low - pl * (shrink2 - move2).clamp_min(0.)
    high = high - pr * (shrink2 + move2).clamp_min(0.)
    loss = torch.minimum(cap, torch.maximum(low, high).clamp_min(0.))
    paid = paid1 + paid2
    value = base - paid.abs().sum(1) - (free - paid).abs().sum(1) - loss.sum(1)
    # Cover both matrix contractions and their join before cancellation.
    scale = (((left + right) * (rad + mid.abs()) + (w.abs() + eta.abs()) * c.rho + loss).sum(1)
             + free.abs().sum(1) + allowance)
    value -= 96 * eps * (n + free.shape[1] + 16) * scale
    value = torch.where(value.isfinite(), value, -torch.inf)

    # The slope proposal changes no bound already computed.
    move, shrink = move1 + move2, shrink1 + shrink2
    lo = torch.minimum(-c.lo, (rad - mid - (shrink - move).clamp_min(0.)).clamp_min(0.))
    hi = torch.minimum(c.hi, (rad + mid - (shrink + move).clamp_min(0.)).clamp_min(0.))
    chord = hi / (lo + hi).clamp_min(1.e-30)
    alpha = (c.slope - u / w.clamp_max(-1.e-30)).clamp(0., 1.)
    alpha += .4 * (mid - move) / (c.hi - c.lo)
    update = w * (c.slope - torch.where(w > 0, chord, alpha.clamp(0., 1.)))
    return value, (.2 * u + .8 * update, move, shrink), loss, first + second
