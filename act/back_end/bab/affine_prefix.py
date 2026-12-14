"""Bounds for a prefix of an ordered affine basis, shared by search and cuts.

For a prefix of selected neurons, let v be the input and unselected
residuals, and r be the selected residuals. The shared affine rows give

    f = b + d v + h r,       z = c + A v + R r.

In a child, r_i = (phase_i - slope_i) z_i with z_i between 0 and
the active upper (inactive lower) endpoint. Add q (c + A v + R r - z)
to f. For ANY q this is zero on actual network evaluations. Minimizing
over the independent v and z boxes gives a lower bound. In particular
h + q R must include dependencies between splits in different layers.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from act.back_end.bab.affine_basis import AffineBasis


@dataclass
class Prefix:
    bias: torch.Tensor
    matrix: torch.Tensor
    selected: torch.Tensor
    slope: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    roundoff: torch.Tensor

    @classmethod
    def make(cls, basis: AffineBasis, depth: int):
        sel = basis.columns[:depth]
        free = torch.ones_like(basis.lower, dtype=torch.bool)
        free[sel] = False
        coeff = basis.coeff[:depth+1, free]
        lower, upper = basis.lower[free], basis.upper[free]
        center = (lower + upper) * .5
        radius = torch.maximum(center - lower, upper - center)
        # Size of each *uncentered* row. A guard on the final small
        # margin alone cannot protect cancellation during centering.
        scale = basis.coeff[:depth+1].abs() @ torch.maximum(basis.lower.abs(), basis.upper.abs())
        scale += basis.bias[:depth+1].abs()
        scale[1:] += torch.maximum(basis.hi[:depth], -basis.lo[:depth])
        allowance = scale * (8 * torch.finfo(coeff.dtype).eps * (len(free) + depth + 4))
        if basis.roundoff is not None:
            allowance += basis.roundoff[:depth+1]
        return cls(basis.bias[:depth+1] + coeff @ center, coeff * radius,
                   basis.coeff[:depth+1, sel], basis.slope[:depth], basis.lo[:depth], basis.hi[:depth], allowance)

    def bound(self, phases, q):
        """Re-evaluate every trial from its actual multipliers."""
        weights = self.selected[0] + q @ self.selected[1:]
        a = phases.to(q.dtype) - self.slope
        end = torch.where(phases, self.hi, self.lo)
        reduced = self.matrix[0] + q @ self.matrix[1:]
        cost = ((a * weights - q) * end).clamp_max(0).sum(1)
        value = self.bias[0] + (q * self.bias[1:]).sum(1) + cost - reduced.abs().sum(1)
        return value - (self.roundoff[0] + q.abs() @ self.roundoff[1:]), reduced

    def trial(self, phases, warm, iterations, *, certificate=False, step_scale=.45):
        """Warm-start the sign constraints, including cross-layer residuals."""
        a = phases.to(warm.dtype) - self.slope
        h, cross = self.selected[0], self.selected[1:]
        lo = torch.where(phases, 0., self.lo)
        hi = torch.where(phases, self.hi, 0.)
        q = warm + a * h
        # Truncated fixed-point sweeps. bound() includes the full remainder.
        for _ in range(2):
            q = warm + a * (h + q @ cross)
        value, reduced = self.bound(phases, q)
        best = warm
        if certificate:
            best_q = q
        for step in range(iterations):
            free_z = self.bias[1:] - reduced.sign() @ self.matrix[1:].T
            z = free_z
            for _ in range(2):
                z = free_z + (a * z) @ cross.T
            # Proximal update for the support function of [lo, hi].
            rate = (step_scale / (step+1)**.5) * (h + q @ cross).abs() / (self.hi - self.lo)
            proposal = (warm + rate * (z - hi)).clamp_min(0) + (warm + rate * (z - lo)).clamp_max(0)
            next_q = q + (proposal - warm)
            for _ in range(2):
                next_q = proposal + a * (h + next_q @ cross)
            trial, reduced = self.bound(phases, next_q)
            better = torch.isfinite(trial) & (trial > value)
            if certificate:
                best_q = torch.where(better[:, None], next_q, best_q)
            best = torch.where(better[:, None], proposal, best)
            value = torch.where(better, trial, value)
            warm, q = proposal, next_q
        if certificate:
            return value, best, best_q
        return value, best
