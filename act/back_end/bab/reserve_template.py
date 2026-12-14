"""Reuse FP64 affine rows throughout one fixed split order.

At depth d, columns 0 through d-1 of the permuted matrix correspond to
split residuals. The root input and every unselected residual appear in
the suffix. This module builds immutable views and never accepts a proof.
The caller evaluates the guarded dual on the corresponding prefix.
"""
from __future__ import annotations

import torch

from act.back_end.bab.affine_basis import AffineBasis
from act.back_end.bab.affine_prefix import Prefix
from act.back_end.bab.tight_dual import ColumnCut, ReserveCut


def _suffix_sums(values: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Row d contains base plus the contribution of columns d onward."""
    sums = values.flip(1).cumsum(1).flip(1).T
    return torch.cat((sums, values.new_zeros(1, len(values))), 0).contiguous().add_(base)


class ReserveTemplate:
    """Immutable data for one ordered FP64 basis and one complete reserve.

    The returned Prefix and ReserveCut must be used together. Their free
    columns are ordered differently from Prefix.make, but q still has the
    original decision order. No object changes when a later depth is used.
    """

    def __init__(self, basis: AffineBasis):
        if basis.coeff.dtype != torch.float64:
            raise ValueError("an FP64 basis is required")
        n = len(basis.columns)
        dim = len(basis.lower)
        if basis.coeff.shape != (n + 1, dim):
            raise ValueError("one preactivation row is required per candidate")
        self.basis = basis
        unsorted = torch.ones_like(basis.lower, dtype=torch.bool)
        unsorted[basis.columns] = False
        order = torch.cat((basis.columns, torch.where(unsorted)[0]))
        if len(order) != dim:
            raise ValueError("the same column cannot appear twice")
        # Coordinates d: are exactly the free box for prefix length d.
        # Preserve all non-shortlisted residuals, including those that
        # appear to have zero objective coefficient at the root.
        self.order = order
        self.targets = torch.arange(n, device=order.device)
        lower, upper = basis.lower[order], basis.upper[order]
        center = .5 * (lower + upper)
        radius = torch.maximum(center - lower, upper - center)
        self.radius = radius[:n]
        self.rho = upper[:n]
        coeff = basis.coeff.index_select(1, order)
        self.influence = coeff[:, :n].clone(memory_format=torch.contiguous_format)
        self.matrix = coeff * radius
        self.absolute = self.matrix.abs()

        # Only the first n columns can ever be split. Reduce the rest once.
        # Suffix summation avoids subtracting large values after centering.
        fixed = basis.bias + coeff[:, n:] @ center[n:]
        self.bias = _suffix_sums(self.influence * center[:n], fixed)
        self.width = _suffix_sums(self.absolute[1:, :n], self.absolute[1:, n:].sum(1))
        scale = coeff.abs() @ torch.maximum(lower.abs(), upper.abs()) + basis.bias.abs()
        eps = torch.finfo(coeff.dtype).eps
        # Keep the ordinary allowances and pay for the two accumulations
        # and final join before any cancellation. Both sums touch <= dim
        # entries in total. A common maximum covers every depth <= n.
        self.guard = (scale[1:] + self.rho) * (40 * eps * (dim + n + 12))
        scale[1:] += torch.maximum(basis.hi, -basis.lo)
        self.prefix_guard = scale * (16 * eps * (dim + n + 8))
        if basis.roundoff is not None:
            self.guard += basis.roundoff[1:]
            self.prefix_guard += basis.roundoff
        # Keep the inner ColumnCut independently usable. Its masked view
        # never charges a target's slack to another target.
        self.masked = self.matrix[1:].clone()
        self.masked[:, :n].zero_()
        self.masked_abs = self.masked.abs()

    def make(self, depth: int, count: int | None = None) -> tuple[Prefix, ReserveCut]:
        """Return a matching Prefix and ReserveCut.

        The default includes every remaining row. Pass a count to respect
        a smaller target budget, with the ordinary construction used when
        that budget would exclude a row.
        """
        b = self.basis
        n = len(b.columns)
        if not 0 <= depth <= n:
            raise ValueError("invalid prefix depth")
        if count is not None and count < n - depth:
            return Prefix.make(b, depth), ReserveCut.make(b, depth, count)
        top = slice(0, depth + 1)
        rest = slice(depth + 1, None)
        prefix = Prefix(self.bias[depth, top], self.matrix[top, depth:],
                        self.influence[top, :depth], b.slope[:depth], b.lo[:depth],
                        b.hi[:depth], self.prefix_guard[top])
        cut = ColumnCut(
            self.targets[:n-depth], b.slope[depth:], self.rho[depth:], self.radius[depth:],
            self.bias[depth, rest], self.width[depth, depth:], self.masked[depth:, depth:],
            self.masked_abs[depth:, depth:], self.influence[rest, :depth], self.guard[depth:],
            self.matrix[rest, depth:n], b.lo[depth:], b.hi[depth:])
        return prefix, ReserveCut(cut, self.matrix[rest, depth:], self.absolute[rest, depth:])
