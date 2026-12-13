"""Complete binary search with different residual decisions in each lane.

Only an exhausted partition can close a row. A CLIMB seed retains its
original ordered prefix. Later signs are indexed by column identity, so
two siblings can split on different neurons without changing the matrix.
"""
from __future__ import annotations

from time import monotonic

import torch
from torch.nn.functional import pad

from act.back_end.bab.layered_prices import layered_prices
from act.back_end.bab.reserve_template import ReserveTemplate
from act.back_end.bab.sparse_reserve import SparseReserve
from act.back_end.solver.solver_dual import certification_tolerance


class LaneReserve:
    """An immutable, complete, normalized reserve at depth zero."""

    def __init__(self, basis, initial, k):
        n = len(basis.columns)
        if (not 0 < k <= n or initial.shape != (n, 2) or initial.dtype != torch.float64
                or n != len(basis.lower) - basis.input_dim):
            raise ValueError("expected both initial multipliers and a complete residual basis")
        t = ReserveTemplate(basis)
        self.pre, reserve = t.make(0)
        self.c = reserve.cut
        self.ops = SparseReserve(t).at(0, reserve)
        self.k = k
        self.initial = initial[:k]
        self.root = t.influence[0, :k]
        self.cross = t.influence[1:k+1, :k].contiguous()
        self.tail = t.influence[k+1:, :k].contiguous()
        self.squared = reserve.matrix[:k, n:].square()
        self.endpoints = torch.stack((self.c.lo[:k], self.c.hi[:k]), dim=1)
        self.axes = torch.stack((-self.c.slope[:k], 1. - self.c.slope[:k]), dim=1)

    def bound(self, signs, state):
        """Return a fresh lower bound, proposed prices and split features.

        For each residual r = ReLU(z)-s*z add u*(affine_z-z) and
        eta*(box_r-r) to the objective. For a decided sign, r=a*z.
        Its exact support is max(0,(u+eta*a)*end), where end is the
        signed phase endpoint. Pay this once and disable both unassigned
        endpoint losses. Even when eta cancels a coefficient analytically,
        retain the actual floating-point remainder in the free box.
        """
        c, k = self.c, self.k
        u, old_move, old_shrink, beta = state
        if (signs.shape != (len(u), k) or signs.dtype != torch.int8
                or any(t.shape != u.shape for t in (old_move, old_shrink))
                or u.shape != (len(signs), len(c.target)) or beta.shape != signs.shape
                or any(t.dtype != torch.float64 for t in state)):
            raise ValueError("expected one signed mask and FP64 proposal per lane")
        decided = signs != 0
        a = (signs > 0).double() - c.slope[:k]
        end = torch.where(signs > 0, c.hi[:k], c.lo[:k]).masked_fill(~decided, 0.)
        # Four partial substitutions propose u. No convergence is required.
        old = update = u[:, :k]
        common = self.root + u[:, k:] @ self.tail
        for _ in range(4):
            update = torch.where(decided, beta + a * (common + update @ self.cross), old)
        u = torch.cat((update, u[:, k:]), dim=1)
        free = self.pre.matrix[0] + self.ops.forward(u)
        n = u.shape[1]
        w = -free[:, :n] / c.radius
        need = torch.minimum(u / c.slope.clamp_min(1.e-30),
                             -u / (1. - c.slope).clamp_min(1.e-30))
        eta = torch.maximum(w, need)
        eta[:, :k] = torch.where(decided, w[:, :k], eta[:, :k])
        free[:, :n] += eta * c.radius
        base = self.pre.bias[0] + (u * c.bias + eta * (.5 * c.rho)).sum(1)
        base -= (end * (update + a * eta[:, :k])).clamp_min(0.).sum(1)
        base -= self.pre.roundoff[0] + u.abs() @ c.guard
        left = (eta * c.slope - u).clamp_min(0.)
        right = (eta * (1. - c.slope) + u).clamp_min(0.)
        left[:, :k].masked_fill_(decided, 0.)
        right[:, :k].masked_fill_(decided, 0.)
        # Include the two products before cancellation, even near z=0.
        scale = (end.abs() * (update.abs() + a.abs() * eta[:, :k].abs())).sum(1)
        value, (prop, move, shrink), loss, factor = layered_prices(
            c, self.ops, u, w, eta, left, right, base, free, (old_move, old_shrink), allowance=scale)
        valid = ((signs >= -1) & (signs <= 1)).all(1)
        value = value.masked_fill(~valid, -torch.inf)
        # Every quantity below is just a suggestion for future children.
        z = c.bias[:k] - move[:, :k]
        rate = 5. * w[:, :k].abs() / (c.hi[:k] - c.lo[:k])
        new_beta = _prox(beta, rate, z, end).masked_fill(~decided, 0.)
        prop[:, :k] = torch.where(decided, update, prop[:, :k])
        features = (w[:, :k], update, loss[:, :k], z, free[:, n:], factor[:, :k])
        return value, (prop, move, shrink, new_beta), features

    def choose(self, depth, signs, gap, features, old_beta, beta):
        """Estimate both gains with a local quadratic for ordering only."""
        c, k = self.c, self.k
        if depth < 48:
            choice = signs.new_full((len(signs),), depth, dtype=torch.long)
            return choice, self.initial[depth].expand(len(signs), -1), beta
        w, update, loss, z, prices, factor = features
        width = min(k, max(256, depth + 176))
        size = prices.abs().mean(1, keepdim=True).clamp_min(1.e-25)
        weights = prices.abs().clamp_min(.2 * size).reciprocal()
        curvature = .5 * (weights @ self.squared[:width].T).clamp_min(1.e-15)
        if depth >= 144:
            # Correct the center using decided residuals. Neither this
            # reconstruction nor the quadratic estimate enters the proof.
            tangent = (signs > 0).double() - c.slope[:k]
            center = (1. - factor) * c.radius[:k]
            raw = z
            for _ in range(2):
                change = (tangent * z - center).masked_fill(signs == 0, 0.)
                z = raw + change @ self.cross.T
            active = signs[:, :width]
            end = torch.where(active > 0, c.hi[:width], c.lo[:width])
            extra = _prox(old_beta[:, :width], .18 / curvature, z[:, :width], end)
            beta[:, :width] = .5 * (beta[:, :width] + extra.masked_fill(active == 0, 0.))
        edge = -w[:, :width, None] * self.axes[:width] - update[:, :width, None]
        p = self.initial[:width]
        v, h = z[:, :width, None], curvature[:, :, None]
        # Compare zero, half and full initial price for each sign.
        linear = p * (v - h * edge) - (p * self.endpoints[:width]).clamp_min(0.)
        quadratic = .5 * h * p.square()
        full, half = linear - quadratic, .5 * linear - .25 * quadratic
        inc = torch.maximum(full, half).clamp_min(0.)
        gain = loss[:, :width, None] + edge * (v - .5 * h * edge) + inc
        score = gain.amin(2) + .22 * torch.minimum(gain.amax(2), 1.2 * gap[:, None])
        # Leave every free choice above the sentinel, even on overflow.
        score = torch.nan_to_num(score, nan=-torch.finfo(score.dtype).max)
        choice = score.masked_fill(signs[:, :width] != 0, -torch.inf).argmax(1)
        rows = torch.arange(len(signs), device=signs.device)
        ids = (rows, choice)
        price = torch.where(full[ids] >= inc[ids], p[choice],
                            torch.where(half[ids] > 0., .5 * p[choice], 0.))
        return choice, price, beta


def _prox(beta, rate, z, end):
    return ((beta + rate * (z - end.clamp_min(0.))).clamp_min(0.)
            + (beta + rate * (z - end.clamp_max(0.))).clamp_max(0.))


def _children(signs, state, choice, price):
    """Both closed half-spaces are mandatory, including their shared zero."""
    idx = choice.repeat(2)[:, None]
    children = signs.repeat(2, 1)
    side = torch.ones_like(choice, dtype=signs.dtype)
    children.scatter_(1, idx, torch.cat((-side, side))[:, None])
    proposals = tuple(x.repeat(2, 1) for x in state)
    proposals[-1].scatter_(1, idx, price.T.reshape(-1, 1))
    return children, proposals


@torch.no_grad()
def partition(basis, initial, phases, threshold, deadline, max_nodes, frontier_cap,
              chunk, report, history=None, *, limit=768, projection_plan=None):
    """Consume the complete surviving sign table of one objective."""
    begin = phases.shape[1]
    n = len(basis.columns)
    k = min(n, limit)
    if not (0 < begin <= k and len(phases) and phases.dtype == torch.bool and chunk > 0):
        raise ValueError("expected a nonempty Boolean prefix partition and a positive chunk")
    guard = certification_tolerance(threshold)
    smallest = basis.coeff.new_tensor(torch.inf)
    report.update(lane_nodes=0, lane_pruned=0)
    signs = pad(phases.to(torch.int8) * 2 - 1, (0, k - begin))
    beta = initial[:begin].gather(1, phases.long().T).T.contiguous()
    u = initial.new_zeros(len(signs), n)
    state = (u, u, u, pad(beta, (0, k - begin)))
    if monotonic() >= deadline:
        return "time", smallest
    support = None
    if projection_plan and any(begin < d <= k for d in projection_plan):
        from act.back_end.bab.climb_residual import MaskProjection
        support = MaskProjection(projection_plan, k)
    reserve = LaneReserve(basis, initial, k)
    for depth in range(begin, k + 1):
        if report["nodes"] + len(signs) > max_nodes:
            return "nodes", smallest
        pieces = []
        remaining = 0
        worst = smallest.new_tensor(torch.inf)
        for i in range(0, len(signs), chunk):
            if monotonic() >= deadline:
                return "time", smallest
            sl = slice(i, i + chunk)
            value, proposal, features = reserve.bound(signs[sl], tuple(x[sl] for x in state))
            band = torch.maximum(guard, certification_tolerance(value.to(threshold)))
            slack = value - threshold
            closed = value.isfinite() & (slack > band)
            smallest = torch.minimum(smallest, slack.masked_fill(~closed, torch.inf).amin())
            worst = torch.minimum(worst, value.amin())
            keep = torch.where(~closed)[0]
            for key in ("nodes", "lane_nodes", "reserve_nodes"):
                report[key] += len(value)
            report["lane_pruned"] += len(value) - len(keep)
            if depth > begin:
                report["warm_nodes"] += len(value)
            if not len(keep):
                continue
            if depth == k:
                return "depth", smallest
            remaining += len(keep)
            if remaining > frontier_cap:
                return "frontier", smallest
            live = signs[sl].index_select(0, keep)
            prices = tuple(x.index_select(0, keep) for x in proposal)
            gap = (band - slack).index_select(0, keep).clamp_min(1.e-6)
            choice, price, beta = reserve.choose(
                depth, live, gap, tuple(x.index_select(0, keep) for x in features),
                state[-1][sl].index_select(0, keep), prices[-1])
            if bool(live.gather(1, choice[:, None]).any()):
                return "order", smallest
            child, seed = _children(live, (*prices[:3], beta), choice, price)
            # The initial prefixes already agree with a CLIMB row. Check
            # new decisions, including noncontiguous slots chosen by the
            # adaptive ordering. Discard only incompatible children.
            if support is not None and (depth + 1 in support.depths if depth < 48
                                        else support.depths[-1] > 48):
                allowed = torch.where(support.allowed(child))[0]
                saved = len(child) - len(allowed)
                report["saved_bounds"] += saved
                report["projected_out"] += saved
                if not len(allowed):
                    continue
                if saved:
                    child = child.index_select(0, allowed)
                    seed = tuple(x.index_select(0, allowed) for x in seed)
            pieces.append((child, seed))
        if not pieces:
            remaining = 0
        report.update(depth=depth, frontier=remaining, peak=max(report["peak"], remaining))
        if history is not None:
            history.append(dict(depth=depth, open=remaining, min_lb=float(worst), adaptive=True))
        if not pieces:
            return ("closed" if monotonic() < deadline else "time"), smallest
        signs = torch.cat([pair[0] for pair in pieces])
        state = tuple(torch.cat(group) for group in zip(*(p[1] for p in pieces), strict=True))
    return "depth", smallest
