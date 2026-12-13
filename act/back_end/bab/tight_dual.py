"""Batched Lagrangian bounds with a reserve of unsplit unstable ReLUs."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from act.back_end.bab.affine_basis import AffineBasis

from act.back_end.bab.substitution import Prefix


def bound(problem: Prefix, phases: torch.Tensor, q: torch.Tensor):
    """Evaluate the dual for ANY q. Unsplit neurons retain both nonzero endpoints."""
    n = phases.shape[1]
    w = problem.selected[0] + q @ problem.selected[1:]
    reduced = problem.matrix[0] + q @ problem.matrix[1:]
    off = (-problem.slope * w - q) * problem.lo
    on = ((1 - problem.slope) * w - q) * problem.hi
    endpoints = torch.cat((torch.where(phases, on[:, :n], off[:, :n]),
                           torch.minimum(off[:, n:], on[:, n:])), 1)
    value = (problem.bias[0] + (q * problem.bias[1:]).sum(1)
             + endpoints.clamp_max(0).sum(1) - reduced.abs().sum(1))
    guard = problem.roundoff[0] + q.abs() @ problem.roundoff[1:]
    return value - guard, reduced, w


def trial(problem: Prefix, phases: torch.Tensor, warm: torch.Tensor, iterations: int,
          rate: float = .45, alpha_rate: float = .5, sweeps: int = 2, certificate: bool = False):
    """Fit split multipliers and the lower-envelope slopes of unsplit candidates.

    The split columns of warm carry beta, the reserve columns carry alpha minus
    the original slopes. Only bound() determines which domains are certified.
    """
    n = phases.shape[1]
    h, cross = problem.selected[0], problem.selected[1:]
    lo, hi = problem.lo, problem.hi
    width = hi - lo
    chord = hi / width - problem.slope
    intercept = -hi * lo / width
    a = phases.to(warm.dtype) - problem.slope[:n]
    l = torch.where(phases, 0., lo[:n])
    u = torch.where(phases, hi[:n], 0.)
    q = torch.zeros_like(warm)
    best = warm
    for step in range(iterations + 1):
        beta, alpha = warm[:, :n], warm[:, n:]
        for _ in range(sweeps + 1):
            w = h + q @ cross
            slope = torch.where(w[:, n:] < 0, chord[n:], alpha)
            q = torch.cat((beta + a * w[:, :n], slope * w[:, n:]), 1)
        trial_v, reduced, w = bound(problem, phases, q)
        if not step:
            value = trial_v
            best_q = q
        else:
            good = torch.isfinite(trial_v) & (trial_v > value)
            best = torch.where(good[:, None], warm, best)
            if certificate:
                best_q = torch.where(good[:, None], q, best_q)
            value = torch.where(good, trial_v, value)
        if step == iterations:
            break
        free = problem.bias[1:] - reduced.sign() @ problem.matrix[1:].T
        z = free
        offset = torch.where(w[:, n:] < 0, intercept[n:], 0.)
        slope = torch.cat((a, slope), 1)
        for _ in range(sweeps):
            residuals = z * slope
            residuals[:, n:] += offset
            z = free + residuals @ cross.T
        scale = (1 + step)**-.5
        eta = rate * scale * w[:, :n].abs() / width[:n]
        beta = ((beta + eta * (z[:, :n] - u)).clamp_min(0)
                + (beta + eta * (z[:, :n] - l)).clamp_max(0))
        alpha = (alpha + (alpha_rate * scale * z[:, n:] / width[n:])).clamp(
            min=-problem.slope[n:], max=1 - problem.slope[n:])
        warm = torch.cat((beta, alpha), 1)
    return (value, best, best_q) if certificate else (value, best)


@dataclass(frozen=True)
class ColumnCut:
    """Charge incompatible residual extrema to the same free-variable costs.

    In the normalized free box, p is Prefix.bound's reduced row. Its box
    minimum leaves slack |p_i|(1 + sign(p_i) v_i) for every column i.
    A target residual r_j = max(-s_j z_j, (1-s_j) z_j) gives slack
    w_j (rho_j-r_j) when its reduced coefficient is negative, where rho
    is its box maximum, and w is in the original, unscaled coordinates.

    For each NON-target i, fix a fraction g_i of the box to the objective
    minimizer -sign(p_i). Relax the remaining fraction independently for
    each target. At any real v, the resulting upper bound on r_j can be
    wrong by at most

      sum_i g_i (1+sign(p_i) v_i) D_ji,

    where D_ji = max(-s_j sign(p_i) A_ji, (1-s_j) sign(p_i) A_ji).
    This follows by applying the two affine pieces to z_j separately.
    Choosing g_i <= |p_i| / sum_j w_j D_ji pays for every such error
    from the original slack. Target columns are excluded to preclude
    double spending. The split intervals are never fixed by this cut.
    """

    target: torch.Tensor
    slope: torch.Tensor
    rho: torch.Tensor
    radius: torch.Tensor
    bias: torch.Tensor
    width: torch.Tensor
    matrix: torch.Tensor
    absolute: torch.Tensor
    cross: torch.Tensor
    guard: torch.Tensor
    extra: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor

    @classmethod
    def make(cls, basis: AffineBasis, depth: int, count: int = 160):
        """Use the same selected columns and free-box normalization as Prefix."""
        if basis.coeff.dtype != torch.float64:
            raise ValueError("ColumnCut requires an FP64 basis")
        if not 0 <= depth <= len(basis.columns) or count < 0:
            raise ValueError("invalid prefix depth or reserve count")
        candidates = basis.columns[depth:]
        score = -basis.coeff[0, candidates] * basis.upper[candidates]
        idx = depth + score.argsort(descending=True, stable=True)[:count]
        columns = basis.columns[idx]
        selected = basis.columns[:depth]
        free = torch.ones_like(basis.lower, dtype=torch.bool)
        free[selected] = False
        target = free.long().cumsum(0)[columns] - 1
        low, high = basis.lower[free], basis.upper[free]
        center = (low + high) * .5
        radius = torch.maximum(center - low, high - center)
        rows = basis.coeff[idx + 1]
        coeff = rows[:, free]
        bias = basis.bias[idx + 1] + coeff @ center
        matrix = coeff * radius
        width = matrix.abs().sum(1)
        # Include target coordinates in the original widths, but never
        # use their slack to tighten the bounds on any other coordinate.
        extra = matrix[:, target]
        matrix[:, target] = 0.
        scale = rows.abs() @ torch.maximum(basis.lower.abs(), basis.upper.abs())
        scale += basis.bias[idx + 1].abs() + basis.upper[columns]
        guard = scale * (32 * torch.finfo(rows.dtype).eps * (len(free) + depth + 8))
        if basis.roundoff is not None:
            guard += basis.roundoff[idx + 1]
        return cls(target, basis.slope[idx], basis.upper[columns], radius[target],
                   bias, width, matrix, matrix.abs(), rows[:, selected], guard, extra, basis.lo[idx], basis.hi[idx])

    def improvement(self, problem: Prefix, phases: torch.Tensor, reduced: torch.Tensor):
        """Return additional slack using exactly the row that supplied the bound."""
        eps = torch.finfo(reduced.dtype).eps
        n = phases.shape[1]
        a = phases.to(problem.lo.dtype) - problem.slope[:n]
        rmax = torch.where(phases, problem.hi[:n], problem.lo[:n]) * a
        if n < len(problem.lo):
            extra = torch.maximum(-problem.slope[n:]*problem.lo[n:],
                                  (1-problem.slope[n:])*problem.hi[n:])
            rmax = torch.cat((rmax,extra.expand(len(phases),-1)),1)
        mid = self.bias + .5 * (rmax @ self.cross.T)
        rad = self.width + .5 * (rmax @ self.cross.abs().T) + self.guard
        w = (-reduced[:, self.target]).clamp_min(0.) / self.radius
        # D_ji = .5 |A_ji| + (.5-s_j) sign(p_i) A_ji. Guard the
        # unsigned sum before cancellation in the second product.
        pad = 16 * eps * (len(self.target) + 8)
        denom = (.5 + pad) * (w @ self.absolute)
        denom += ((w * (.5 - self.slope)) @ self.matrix) * reduced.sign()
        factor = (reduced / denom.clamp_min(torch.finfo(reduced.dtype).tiny)).clamp(-1, 1)
        mid -= factor @ self.matrix.T
        rad -= factor.abs() @ self.absolute.T
        maximum = torch.maximum(-self.slope * (mid - rad), (1 - self.slope) * (mid + rad))
        gains = (self.rho - maximum.clamp_min(0.)).clamp_min(0.)
        return (1 - pad) * (w * gains).sum(1)

    def bound(self, problem: Prefix, phases: torch.Tensor, q: torch.Tensor, *, rounds=0):
        """Recompute both terms together, including the guard on the split dual."""
        if phases.shape[1] < len(problem.lo):
            value, reduced, _ = bound(problem, phases, q)
        elif phases.shape[1] == len(problem.lo):
            value, reduced = problem.bound(phases, q)
        else:
            raise ValueError("phase count exceeds selected columns")
        if rounds:
            return value + self.rebalance(problem, phases, reduced, rounds)
        return value + self.improvement(problem, phases, reduced)

    def rebalance(self, problem, phases, reduced, rounds):
        eps = torch.finfo(reduced.dtype).eps
        n = phases.shape[1]
        a = phases.to(problem.lo.dtype) - problem.slope[:n]
        rmax = torch.where(phases, problem.hi[:n], problem.lo[:n]) * a
        if n < len(problem.lo):
            extra = torch.maximum(-problem.slope[n:]*problem.lo[n:],
                                  (1-problem.slope[n:])*problem.hi[n:])
            rmax = torch.cat((rmax,extra.expand(len(phases),-1)),1)
        mid = self.bias + .5 * (rmax @ self.cross.T)
        rad = self.width + .5 * (rmax @ self.cross.abs().T) + self.guard
        w = (-reduced[:, self.target]).clamp_min(0.) / self.radius
        pad = 16 * eps * (len(self.target) + 8)
        left = self.rho - self.slope * (rad - mid)
        right = self.rho - (1-self.slope) * (rad + mid)
        la = self.slope.expand_as(w)
        ra = (1-self.slope).expand_as(w)
        for k in range(rounds + 1):
            denom = (.5 + pad) * ((w*(la+ra)) @ self.absolute)
            denom += ((w * (.5*(ra-la))) @ self.matrix) * reduced.sign()
            factor = (reduced / denom.clamp_min(torch.finfo(reduced.dtype).tiny)).clamp(-1, 1)
            fm = factor @ self.matrix.T
            fr = factor.abs() @ self.absolute.T
            add_l = (fr-fm).clamp_min(0.)
            add_r = (fr+fm).clamp_min(0.)
            gains = torch.minimum(self.rho, torch.minimum(left+la*add_l,right+ra*add_r)).clamp_min(0.)
            if k == rounds:
                break
            la = torch.minimum(self.slope,(gains-left).clamp_min(0.)/add_l.clamp_min(1.e-30))
            ra = torch.minimum(1-self.slope,(gains-right).clamp_min(0.)/add_r.clamp_min(1.e-30))
            la = la * (gains>0.)
            ra = ra * (gains>0.)
        return (1 - pad) * (w * gains).sum(1)

    def shifted(self, problem, phases, q, steps=1, damping=.5, rounds=0, beta=True, positive=0.):
        assert phases.shape[1] == len(problem.lo)
        a = phases.to(q.dtype) - problem.slope
        end = torch.where(phases, problem.hi, problem.lo)
        rmax = a*end
        mid = self.bias + .5 * (rmax @ self.cross.T)
        rad = self.width + .5 * (rmax @ self.cross.abs().T) + self.guard
        pad = 16*torch.finfo(q.dtype).eps*(len(self.target)+8)
        u = q.new_zeros(len(phases),len(self.target))
        best = q.new_full((len(phases),),-torch.inf)
        for step in range(steps+1):
            coupling = u @ self.cross
            qq = q
            if step and beta:
                for _ in range(3):
                    qq = q + a * (coupling + (qq - q) @ problem.selected[1:])
            p = problem.matrix[0] + qq @ problem.matrix[1:] + u @ self.matrix
            p[:,self.target] += u@self.extra
            w = problem.selected[0] + qq @ problem.selected[1:] + coupling
            b0 = problem.bias[0] + (qq * problem.bias[1:]).sum(1)
            b0 -= problem.roundoff[0] + qq.abs() @ problem.roundoff[1:]
            b = b0 + (u*self.bias).sum(1) - (u.abs()*self.guard).sum(1)
            b += ((a*w-qq)*end).clamp_max(0.).sum(1) - p.abs().sum(1)
            weight = -p[:,self.target] / self.radius
            l = (weight*self.slope-u).clamp_min(0.)
            r = (weight*(1.-self.slope)+u).clamp_min(0.)
            la, ra = l,r
            for t in range(rounds+1):
                denom = (.5+pad) * ((la+ra)@self.absolute)
                denom += (.5*(ra-la)@self.matrix)*p.sign()
                factor = (p / denom.clamp_min(1.e-30)).clamp(-1.,1.)
                fm = factor @ self.matrix.T
                fr = factor.abs() @ self.absolute.T
                add_l = (fr-fm).clamp_min(0.)
                add_r = (fr+fm).clamp_min(0.)
                left = l*(rad-mid)-la*add_l
                right = r*(rad+mid)-ra*add_r
                cap = torch.maximum(-l*self.lo, r*self.hi)
                loss = torch.minimum(cap,torch.maximum(left,right).clamp_min(0.))
                if t == rounds: break
                la = torch.minimum(l,(l*(rad-mid)-loss).clamp_min(0.)/add_l.clamp_min(1.e-30))
                ra = torch.minimum(r,(r*(rad+mid)-loss).clamp_min(0.)/add_r.clamp_min(1.e-30))
                la = la * (loss<cap)
                ra = ra * (loss<cap)
            corr = weight.clamp_min(0.)*self.rho-loss
            v = b + corr.sum(1) - pad * (weight.abs()*self.rho+loss).sum(1)
            best = torch.maximum(best,v)
            if step == steps: break
            left = torch.minimum(-self.lo,(rad-mid-add_l).clamp_min(0.))
            right = torch.minimum(self.hi,(rad+mid-add_r).clamp_min(0.))
            target = right / (left+right).clamp_min(1.e-30)
            pos = (self.slope + positive*(mid-fm)/(self.hi-self.lo)).clamp(0.,1.)
            u = u.lerp(weight*(self.slope-torch.where(weight>0.,target,pos)),damping)
        return best


def rank_with_cuts(basis: AffineBasis, initial: torch.Tensor, count: int = 440,
                   limit: int = 128, temperature: float = 30.):
    """Re-rank a shortlist from rank_splits by estimating both children's cuts.

    The candidate's own price is zeroed in each heuristic reduced row. A
    common unbranched box makes all trial candidates into one GEMM. These
    scores select a permutation only and must never close a domain.
    """
    from dataclasses import replace

    n = min(len(basis.columns), limit)
    if n < 2:
        return basis, initial
    problem = Prefix.make(basis, 0)
    cut = ColumnCut.make(basis, 0, count)
    center = (basis.lower + basis.upper) * .5
    radius = (basis.upper - basis.lower) * .5
    rows = basis.coeff[1:n+1]
    matrix = rows * radius
    bias = basis.bias[1:n+1] + rows @ center
    candidates = basis.columns[:n]
    h = basis.coeff[0, candidates]
    row_ids = torch.arange(n, device=candidates.device)
    phases = torch.empty((n, 0), device=candidates.device, dtype=torch.bool)
    gain = []
    for phase, end in enumerate((basis.lo[:n], basis.hi[:n])):
        q = initial[:n, phase] + (phase - basis.slope[:n]) * h
        reduced = problem.matrix[0] + q[:, None] * matrix
        reduced[row_ids, candidates] = 0.
        estimate = -h * center[candidates] - reduced.abs().sum(1) + q * bias
        estimate += (-end * initial[:n, phase]).clamp_max(0.)
        gain.append(estimate + cut.rebalance(problem, phases, reduced, 1))
    priority = -torch.logaddexp(-temperature * gain[0], -temperature * gain[1])
    order = torch.arange(len(basis.columns), device=basis.columns.device)
    order[:n] = priority.argsort(descending=True, stable=True)
    rows = torch.cat((order.new_zeros(1), order + 1))
    return replace(basis, coeff=basis.coeff[rows], bias=basis.bias[rows],
                   columns=basis.columns[order], slope=basis.slope[order],
                   lo=basis.lo[order], hi=basis.hi[order],
                   roundoff=None if basis.roundoff is None else basis.roundoff[rows]), initial[order]


@dataclass(frozen=True)
class ReserveCut:
    """Reassign only the price spent on each unsplit ReLU to its two pieces.

    As in ColumnCut.shifted, add u_j (c_j + A_j v + C_j r_split - z_j)
    for each unsplit target. Given the resulting normalized free row p,
    the j-th target has r_j = center_j + radius_j v_j. For ANY eta_j,

        p_j v_j - u_j z_j
          = (p_j + eta_j radius_j) v_j + eta_j center_j
            - (eta_j r_j + u_j z_j).

    Bound the last parenthesis above by the maximum of zero and the two
    linear pieces with nonnegative magnitudes (eta_j s_j - u_j)_+ and
    (eta_j (1-s_j) + u_j)_+. Only the adjusted coefficient is available
    to pay for contraction, even when the same v_j feeds another target.
    For a positive residual coefficient this lets us adjust its relaxation
    slope while retaining any unused price for other preactivations.
    """

    cut: ColumnCut
    matrix: torch.Tensor
    absolute: torch.Tensor

    @classmethod
    def make(cls, basis: AffineBasis, depth: int, count: int = 1400):
        cut = ColumnCut.make(basis, depth, count)
        matrix = cut.matrix.index_copy(1, cut.target, cut.extra)
        return cls(cut, matrix, matrix.abs())

    def bound(self, problem: Prefix, phases: torch.Tensor, q: torch.Tensor, *,
              steps: int = 5, rounds: int = 1, rate: float = 4.,
              seed=None, mix: float = 1., return_prices=False, secant=False):
        """Replay each proposal, retaining the best bound for each lane."""
        if phases.shape != q.shape or q.shape[1] != len(problem.lo):
            raise ValueError("expected one sign and one multiplier per split")
        if steps < 0 or rounds < 0:
            raise ValueError("negative iteration count")
        c = self.cut
        a = phases.to(q.dtype) - problem.slope
        end = torch.where(phases, problem.hi, problem.lo)
        rmax = a * end
        mid = c.bias + .5 * (rmax @ c.cross.T)
        rad = c.width + .5 * (rmax @ c.cross.abs().T) + c.guard
        pad = 32 * torch.finfo(q.dtype).eps * (len(c.target) + 8)
        if not 0 < mix <= 1:
            raise ValueError("dual damping must be in (0,1]")
        if seed is not None and (seed.shape != (len(q), len(c.target)) or
                                 seed.dtype != q.dtype or seed.device != q.device):
            raise ValueError("expected one price per target and phase row")
        # The prior is a trial vector. Replay every term under this node's
        # signs and box, including the induced change in split multipliers.
        u = q.new_zeros(len(q), len(c.target)) if seed is None else seed
        best_u = u
        best = q.new_full((len(q),), -torch.inf)
        for step in range(steps + 1):
            coupling = u @ c.cross
            # Compensate the sign multipliers for the new target rows.
            # This fixed point is a proposal, never a pruning condition.
            qq = q
            for _ in range(3 if step or seed is not None else 0):
                qq = q + a * (coupling + (qq - q) @ problem.selected[1:])
            p = problem.matrix[0] + qq @ problem.matrix[1:] + u @ self.matrix
            w = -p[:, c.target] / c.radius
            # Buy only as much positive residual as needed for the new
            # slope. For a negative coefficient, buy the entire residual.
            needed = torch.minimum(u / c.slope.clamp_min(1e-30),
                                   -u / (1. - c.slope).clamp_min(1e-30))
            eta = torch.maximum(w, needed)
            available = p.index_copy(1, c.target, p[:, c.target] + eta * c.radius)
            split = problem.selected[0] + qq @ problem.selected[1:] + coupling
            base = problem.bias[0] + (qq * problem.bias[1:]).sum(1)
            base += (u * c.bias + eta * (.5 * c.rho)).sum(1) - available.abs().sum(1)
            base += ((a * split - qq) * end).clamp_max(0.).sum(1)
            base -= problem.roundoff[0] + qq.abs() @ problem.roundoff[1:] + u.abs() @ c.guard
            left = (eta * c.slope - u).clamp_min(0.)
            right = (eta * (1. - c.slope) + u).clamp_min(0.)
            cap = torch.maximum(-left * c.lo, right * c.hi)
            price_l, price_r = left, right
            for k in range(rounds + 1):
                denom = (.5 + pad) * ((price_l + price_r) @ self.absolute)
                denom += (.5 * (price_r - price_l) @ self.matrix) * available.sign()
                factor = (available / denom.clamp_min(1e-30)).clamp(-1., 1.)
                move = factor @ self.matrix.T
                shrink = factor.abs() @ self.absolute.T
                off = (shrink - move).clamp_min(0.)
                on = (shrink + move).clamp_min(0.)
                low = left * (rad - mid) - price_l * off
                high = right * (rad + mid) - price_r * on
                loss = torch.minimum(cap, torch.maximum(low, high).clamp_min(0.))
                if k == rounds:
                    break
                # A non-maximal endpoint can return some of its allocation.
                # Clamp to the original slope to preserve the column proof.
                price_l = (left * (rad - mid) - loss).clamp_min(0.) / off.clamp_min(1e-30)
                price_r = (right * (rad + mid) - loss).clamp_min(0.) / on.clamp_min(1e-30)
                price_l = torch.minimum(left, price_l) * (loss < cap)
                price_r = torch.minimum(right, price_r) * (loss < cap)
            guard = pad * ((w.abs() + eta.abs()) * c.rho + loss).sum(1)
            trial = base - loss.sum(1) - guard
            if secant and step == steps:
                # Aggregate the affine parts of the contracted endpoints
                # before taking the support of the remaining shared box.
                from act.back_end.bab.endpoint_secant import endpoint_gain
                trial = trial + endpoint_gain(
                    self, available, .5 * (a * split - qq) * end, rmax,
                    mid, rad, left, right, price_l, price_r, move, shrink, loss, denom)
            if return_prices:
                better = trial.isfinite() & (trial > best)
                best_u = torch.where(better[:,None], u, best_u)
                best = torch.where(better, trial, best)
            else:
                best = torch.maximum(best, trial)
            if step == steps:
                break
            lo = torch.minimum(-c.lo, (rad - mid - off).clamp_min(0.))
            hi = torch.minimum(c.hi, (rad + mid - on).clamp_min(0.))
            chord = hi / (lo + hi).clamp_min(1e-30)
            alpha = (c.slope - u / w.clamp_max(-1e-30)).clamp(0., 1.)
            alpha += rate * (mid - move) / ((c.hi - c.lo) * (step + 1)**.5)
            updated = w * (c.slope - torch.where(w > 0, chord, alpha.clamp(0., 1.)))
            u = updated if mix == 1. else (1. - mix)*u + mix*updated
        return (best, best_u) if return_prices else best
