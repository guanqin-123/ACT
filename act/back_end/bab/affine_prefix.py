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


class FreeBox:
    """The ordered free coordinates shared by a prefix and its column cut."""

    def __init__(self, basis: AffineBasis, depth: int):
        if not 0 <= depth <= len(basis.columns):
            raise ValueError("invalid prefix depth")
        self.basis = basis
        self.selected = basis.columns[:depth]
        mask = torch.ones_like(basis.lower, dtype=torch.bool)
        mask[self.selected] = False
        # Boolean indexing performs a dynamic nonzero scan (and CUDA
        # synchronization) for every use. Compact once in original order.
        self.free = torch.where(mask)[0]
        if len(self.free) != len(mask) - depth:
            raise ValueError("a split coordinate cannot appear twice")
        lower = basis.lower.index_select(0, self.free)
        upper = basis.upper.index_select(0, self.free)
        self.center = (lower + upper) * .5
        self.radius = torch.maximum(self.center - lower, upper - self.center)
        self.magnitude = torch.maximum(basis.lower.abs(), basis.upper.abs())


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
        return cls.from_box(FreeBox(basis, depth))

    @classmethod
    def from_box(cls, box: FreeBox):
        basis, depth = box.basis, len(box.selected)
        rows = basis.coeff[:depth+1]
        coeff = rows.index_select(1, box.free)
        # Size of each *uncentered* row. A guard on the final small
        # margin alone cannot protect cancellation during centering.
        scale = rows.abs() @ box.magnitude
        scale += basis.bias[:depth+1].abs()
        scale[1:] += torch.maximum(basis.hi[:depth], -basis.lo[:depth])
        allowance = scale * (8 * torch.finfo(coeff.dtype).eps * (len(basis.lower) + depth + 4))
        if basis.roundoff is not None:
            allowance += basis.roundoff[:depth+1]
        return cls(basis.bias[:depth+1] + coeff @ box.center, coeff * box.radius,
                   rows.index_select(1, box.selected), basis.slope[:depth], basis.lo[:depth], basis.hi[:depth], allowance)

    def validate_rows(self, phases: torch.Tensor, q: torch.Tensor, *, partial: bool = False) -> None:
        """Prevent broadcasting a sign onto another split or another lane.

        Only bounds that minimize over *both* signs of every unused suffix
        column may accept a shorter phase table.
        """
        depth = len(self.lo)
        if (phases.ndim != 2 or phases.dtype != torch.bool or phases.device != self.matrix.device
                or q.shape != (len(phases), depth) or q.dtype != self.matrix.dtype
                or q.device != phases.device or phases.shape[1] > depth
                or (not partial and phases.shape[1] != depth)):
            raise ValueError("incompatible phase table and split multipliers")

    def bound(self, phases, q):
        """Re-evaluate every trial from its actual multipliers."""
        self.validate_rows(phases, q)
        a = phases.to(q.dtype) - self.slope
        end = torch.where(phases, self.hi, self.lo)
        value, reduced, _ = self._evaluate(q, a, end)
        return value, reduced

    def _evaluate(self, q, a, end):
        weights = self.selected[0] + q @ self.selected[1:]
        reduced = self.matrix[0] + q @ self.matrix[1:]
        cost = ((a * weights - q) * end).clamp_max(0).sum(1)
        value = self.bias[0] + (q * self.bias[1:]).sum(1) + cost - reduced.abs().sum(1)
        return value - (self.roundoff[0] + q.abs() @ self.roundoff[1:]), reduced, weights

    def trial(self, phases, warm, iterations, *, certificate=False, step_scale=.45):
        """Warm-start the sign constraints, including cross-layer residuals."""
        self.validate_rows(phases, warm)
        a = phases.to(warm.dtype) - self.slope
        h, cross = self.selected[0], self.selected[1:]
        lo = torch.where(phases, 0., self.lo)
        hi = torch.where(phases, self.hi, 0.)
        end = torch.where(phases, self.hi, self.lo)
        width = self.hi - self.lo
        q = warm + a * h
        # Truncated fixed-point sweeps. bound() includes the full remainder.
        for _ in range(2):
            q = warm + a * (h + q @ cross)
        value, reduced, weights = self._evaluate(q, a, end)
        best = warm
        if certificate:
            best_q = q
        for step in range(iterations):
            free_z = self.bias[1:] - reduced.sign() @ self.matrix[1:].T
            z = free_z
            for _ in range(2):
                z = free_z + (a * z) @ cross.T
            # Proximal update for the support function of [lo, hi].
            rate = (step_scale / (step+1)**.5) * weights.abs() / width
            proposal = (warm + rate * (z - hi)).clamp_min(0) + (warm + rate * (z - lo)).clamp_max(0)
            next_q = q + (proposal - warm)
            for _ in range(2):
                next_q = proposal + a * (h + next_q @ cross)
            trial, reduced, weights = self._evaluate(next_q, a, end)
            better = torch.isfinite(trial) & (trial > value)
            if certificate:
                best_q = torch.where(better[:, None], next_q, best_q)
            best = torch.where(better[:, None], proposal, best)
            value = torch.where(better, trial, value)
            warm, q = proposal, next_q
        if certificate:
            return value, best, best_q
        return value, best
