"""One FP64 reserve evaluation per level with inherited pricing proposals."""
from __future__ import annotations

import torch

from act.back_end.bab.endpoint_secant import _envelope


@torch.no_grad()
def step(reserve, prefix, phases, q, state=None, *, ops=None):
    """Return the guarded lower bound and three proposal tensors.

    Each state tensor is [lanes, targets] in the current ReserveTemplate
    order. For the next level remove the first target, then copy and filter
    rows like the parent signs. The values need not come from the parent
    for soundness. Only the target multiplier u and a suggestion for
    allocating the current endpoint prices are inherited.

    On the normalized free box write the reduced coefficient as f. The
    analogous split coefficient is t=(a*split-qq)*end/2, since a split
    preactivation equals end*(1+x)/2 with x in [-1,1]. A fraction g of
    free column i goes to the minimizing sign -s, where s=sign(f_i).
    The aggregate endpoint error is at most g D_i (1+s x_i), with

        D_i = sum_j max(-pl_j A_ji s, pr_j A_ji s).

    This holds for any 0<=pl<=left, 0<=pr<=right. All D, g, interval
    supports and secants below are reconstructed on the current node.
    The actual payment g D_i and the absolute support of the remaining
    signed coefficient are both subtracted, including any overpayment.
    """
    c = reserve.cut
    if q.ndim != 2 or q.shape != phases.shape or q.shape[1] != len(prefix.lo):
        raise ValueError("expected a multiplier and phase for every split")
    if q.dtype != torch.float64 or phases.dtype != torch.bool:
        raise ValueError("replay requires FP64 multipliers and Boolean phases")
    batch, depth = q.shape
    n = len(c.target)
    if (c.cross.shape != (n, depth) or reserve.matrix.shape != (n, prefix.matrix.shape[1])
            or reserve.matrix.dtype != q.dtype or prefix.matrix.dtype != q.dtype):
        raise ValueError("the prefix and reserve must be a matching FP64 pair")
    if state is not None:
        if (len(state) != 3 or any(x.shape != (batch, n) or x.device != q.device
                                   or x.dtype != q.dtype for x in state)):
            raise ValueError("expected three FP64 states in the current target order")
        u, old_move, old_shrink = state
    else:
        u = q.new_zeros(batch, n)

    if ops is None:
        def forward(x, absolute=False):
            return x @ (reserve.absolute if absolute else reserve.matrix)
        def reverse(x, absolute=False):
            return x @ (reserve.absolute if absolute else reserve.matrix).T
    else:
        forward, reverse = ops.forward, ops.reverse

    a = phases.to(q.dtype) - prefix.slope
    end = torch.where(phases, prefix.hi, prefix.lo)
    half = .5 * a * end
    mid = c.bias + half @ c.cross.T
    rad = c.width + half @ c.cross.abs().T + c.guard
    eps = torch.finfo(q.dtype).eps
    pad = 32 * eps * (n + 8)
    coupling = u @ c.cross
    qq = q
    if state is not None:
        for _ in range(3):
            qq = q + a * (coupling + (qq - q) @ prefix.selected[1:])
    # ReserveCut's exact Lagrangian at arbitrary u, qq and eta.
    row = prefix.matrix[0] + qq @ prefix.matrix[1:] + forward(u)
    w = -row[:, c.target] / c.radius
    need = torch.minimum(u / c.slope.clamp_min(1.e-30),
                         -u / (1. - c.slope).clamp_min(1.e-30))
    eta = torch.maximum(w, need)
    free = row.index_copy(1, c.target, row[:, c.target] + eta * c.radius)
    split = prefix.selected[0] + qq @ prefix.selected[1:] + coupling
    sign = .5 * (a * split - qq) * end
    base = prefix.bias[0] + (qq * prefix.bias[1:]).sum(1)
    base += (u * c.bias + eta * (.5 * c.rho)).sum(1) + sign.sum(1)
    base -= prefix.roundoff[0] + qq.abs() @ prefix.roundoff[1:] + u.abs() @ c.guard
    left = (eta * c.slope - u).clamp_min(0.)
    right = (eta * (1. - c.slope) + u).clamp_min(0.)
    cap = torch.maximum(-left * c.lo, right * c.hi)

    def contract(pl, pr):
        demand = (.5 + pad) * forward(pl + pr, absolute=True)
        demand += forward(.5 * (pr - pl)) * free.sign()
        demand = demand.clamp_min(0.)
        factor = (free / demand.clamp_min(1.e-30)).clamp(-1., 1.)
        return (factor, factor * demand, reverse(factor),
                reverse(factor.abs(), absolute=True))

    # Cold start performs a preliminary contraction. Inherited estimates
    # replace these four products on later levels. They only propose
    # fractions and are never used for the final endpoint supports.
    if state is None:
        _, _, old_move, old_shrink = contract(left, right)
    off = (old_shrink - old_move).clamp_min(0.)
    on = (old_shrink + old_move).clamp_min(0.)
    low, high = left * (rad - mid), right * (rad + mid)
    hint = torch.maximum(low - left * off, high - right * on).clamp_min(0.)
    pl = torch.minimum(left, (low - hint).clamp_min(0.) / off.clamp_min(1.e-30))
    pr = torch.minimum(right, (high - hint).clamp_min(0.) / on.clamp_min(1.e-30))
    pl, pr = pl * (hint < cap), pr * (hint < cap)

    factor, paid, move, shrink = contract(pl, pr)
    off = (shrink - move).clamp_min(0.)
    on = (shrink + move).clamp_min(0.)
    loss = torch.minimum(cap, torch.maximum(low - pl * off, high - pr * on).clamp_min(0.))
    common = base - paid.abs().sum(1)
    remaining = free - paid
    interval = common - remaining.abs().sum(1) - sign.abs().sum(1) - loss.sum(1)
    intercept, b0, b1 = _envelope(left, right, pl, pr, mid, rad, move, shrink, loss, c.guard)
    joint_free = forward(b0) + factor.abs() * forward(b1)
    joint_sign = half * (b0 @ c.cross)
    secant = common - (remaining - joint_free).abs().sum(1) - (sign - joint_sign).abs().sum(1)
    secant -= intercept.sum(1)
    scale = (((left + right) * (rad + mid.abs()) + (w.abs() + eta.abs()) * c.rho + loss).sum(1)
             + free.abs().sum(1) + sign.abs().sum(1))
    value = torch.maximum(interval, secant) - 64 * eps * (n + free.shape[1] + depth + 16) * scale
    value = torch.where(value.isfinite(), value, -torch.inf)

    # The following update is only for future levels. No profitability
    # assumption about a parent price is required in the replay above.
    lo = torch.minimum(-c.lo, (rad - mid - off).clamp_min(0.))
    hi = torch.minimum(c.hi, (rad + mid - on).clamp_min(0.))
    chord = hi / (lo + hi).clamp_min(1.e-30)
    alpha = (c.slope - u / w.clamp_max(-1.e-30)).clamp(0., 1.)
    alpha += 1.5 * (mid - move) / (c.hi - c.lo)
    update = w * (c.slope - torch.where(w > 0, chord, alpha.clamp(0., 1.)))
    return value, (.2 * u + .8 * update, move, shrink)
