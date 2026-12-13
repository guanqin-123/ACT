"""Aggregate target endpoint costs on the current FP64 reserve.

All inputs must belong to the same replay of ReserveCut.bound. In
particular the target multipliers may be arbitrary (including inherited
prices), but their derived rows, signs and prices must be the current ones.
"""
from __future__ import annotations

import torch


def _envelope(left, right, pl, pr, mid, rad, move, shrink, ceiling, row_error):
    """A common affine majorant of the contracted endpoint losses.

    The free and split columns together form a normalized box x.  Write A
    for the combined matrix and g for the unsigned contracted fractions
    (zero on splits). After paying for contraction a row is bounded by

        max(0, bl + L x, br + R x)
        L = -left A + pl A diag(g),   R = right A - pr A diag(g).

    For any w in [0,1], subtract B x where B = w L + (1-w) R. The three
    remaining intercepts are bounded by ||B||_1, bl + (1-w)||L-R||_1
    and br + w||L-R||_1. Use the intersection of the last two as a
    proposal, then explicitly bound all three, including the zero piece.
    The error in the affine substitution acts as an extra uncontracted
    coordinate. Its contribution to B x is paid here, since it is not
    represented by a column of A.
    """
    bl = -left * mid + pl * move
    br = right * mid - pr * move
    # pl <= left, pr <= right, so the endpoint coefficients have
    # opposite signs in every column. rad includes the row error.
    span = ((left + right) * rad - (pl + pr) * shrink).clamp_min(0.)
    w = (.5 + .5 * (bl - br) / span.clamp_min(1.e-30)).clamp(0., 1.)
    b0 = (1. - w) * right - w * left
    b1 = w * pl - (1. - w) * pr
    # B = b0 A diag(1-g) + (b0+b1) A diag(g).
    zero = b0.abs() * (rad - shrink).clamp_min(0.) + (b0 + b1).abs() * shrink
    intercept = torch.maximum(zero, torch.maximum(bl + (1. - w) * span, br + w * span))
    intercept = intercept + b0.abs() * row_error
    # A constant interval upper bound is also a valid affine envelope.
    use = intercept < ceiling
    return torch.minimum(intercept, ceiling), b0 * use, b1 * use


def endpoint_gain(reserve, available, sign_price, rmax, mid, rad, left, right,
                  price_l, price_r, move, shrink, loss, denom):
    """Nonnegative improvement to the same iteration's guarded dual.

    Call immediately after the last price round, before selecting the best
    multiplier. sign_price = (a * split - qq) * end / 2. denom is the
    current padded column demand for price_l and price_r at sign(available).
    No cached activation or per-parent loss is used.

    For a normalized free coordinate x_i choose a fraction g_i and its
    direction s_i = sign(available_i). Each target can replace g_i x_i
    by -g_i s_i on the priced part of each endpoint, provided we pay for
    the error. For that column the total cost is at most

        g_i denom_i (1 + s_i x_i).

    The usual interval calculation chooses g_i denom_i <= |available_i|.
    We also allow larger payments. Subtract the entire cost, including
    the absolute support of any leftover coefficient of either sign.
    """
    c = reserve.cut
    if available.dtype != torch.float64:
        raise ValueError("endpoint secants require an FP64 reserve")
    batch, width = available.shape
    targets, depth = c.cross.shape
    if (reserve.matrix.shape != (targets, width) or denom.shape != available.shape
            or sign_price.shape != (batch, depth) or rmax.shape != sign_price.shape
            or any(v.shape != (batch, targets) for v in
                   (mid, rad, left, right, price_l, price_r, move, shrink, loss))):
        raise ValueError("endpoint data do not match the current reserve")
    # The first envelope proposes a contraction that tries to cancel each
    # free column after the affine endpoint contributions are aggregated.
    _, b0, b1 = _envelope(left, right, price_l, price_r, mid, rad,
                          move, shrink, loss, c.guard)
    s = available.sign()
    demand = denom.clamp_min(0.)
    residual = available - b0 @ reserve.matrix
    slope = demand + s * (b1 @ reserve.matrix)
    fraction = (s * residual / slope.clamp_min(1.e-30)).clamp(0., 1.)
    direction = s * fraction
    g = direction.abs()
    paid = demand * direction

    # Replay the proposal on this lane's full affine rows. This stage is
    # independent of the quality of the proposal or of its warm start.
    move = direction @ reserve.matrix.T
    shrink = g @ reserve.absolute.T
    low = left * (rad - mid) - price_l * (shrink - move).clamp_min(0.)
    high = right * (rad + mid) - price_r * (shrink + move).clamp_min(0.)
    cap = torch.maximum(-left * c.lo, right * c.hi)
    ceiling = torch.minimum(cap, torch.maximum(low, high).clamp_min(0.))
    intercept, b0, b1 = _envelope(left, right, price_l, price_r, mid, rad,
                                  move, shrink, ceiling, c.guard)
    free_row = b0 @ reserve.matrix + g * (b1 @ reserve.matrix)
    split_row = .5 * rmax * (b0 @ c.cross)
    gain = (loss - intercept).sum(1)
    gain += (available.abs() - paid.abs() - (available - paid - free_row).abs()).sum(1)
    gain += (sign_price.abs() - (sign_price - split_row).abs()).sum(1)
    # Cover the reductions on uncentered endpoint magnitudes and original
    # column costs, even when the final row experiences severe cancellation.
    eps = torch.finfo(available.dtype).eps
    scale = (((left + right) * (rad + mid.abs()) + loss).sum(1)
             + available.abs().sum(1) + sign_price.abs().sum(1))
    gain -= 64 * eps * (width + targets + depth + 16) * scale
    return torch.where(gain.isfinite(), gain.clamp_min(0.), 0.)
