# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Fold: columns every live frontier row fixes to one sign join the plan row."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from act.back_end.bab.frontier import TensorFrontier
from act.back_end.bab.frontier_columns import ColumnPlan
from act.back_end.core import Bounds


class ColumnFold:
    """The plan row ``m`` over the slab columns (0 where a column is not folded).

    Every live row, and every row later derived from one (Branch copies it,
    Lift only fills zeros, Merge drops only a column on which two rows
    disagree), agrees with ``m`` on its columns (I3). So the root may assume
    ``m``: folded neurons are clamped once in the shared root bounds, and a
    core read after a fold holds on R(c) ∩ R(m) and is stored as c ∪ m.
    """

    def __init__(self, plan: ColumnPlan) -> None:
        self.plan = plan
        self.m = torch.zeros(plan.padded_width, dtype=torch.int8, device=plan.col_literal.device)
        self.version = 0
        self.literals = plan.col_literal.new_empty(0).to(torch.long)

    @property
    def folded(self) -> torch.Tensor:
        return self.m != 0

    def apply(self, slab: TensorFrontier, slots: torch.Tensor) -> torch.Tensor | None:
        """Assert I3 on the live rows, then fold their new uniform columns.

        Returns the newly folded column mask, or None when no column is new.
        """
        if not slots.numel():
            return None
        signs = slab.S[slots]
        folded = self.folded
        low, high = signs.amin(0), signs.amax(0)
        new = (low == high) & (low != 0) & ~folded
        violated, fresh = torch.stack((
            (signs[:, folded] != self.m[folded]).any(), new.any(),
        )).tolist()
        assert not violated, "CLIMB invariant violated: a live row disagrees with the plan row (I3)"
        if not fresh:
            return None
        self.m = torch.where(new, low, self.m)
        self.version += 1
        signs = self.m[:self.plan.col_literal.numel()]
        self.literals = (self.plan.col_literal.to(torch.long) * signs.to(torch.long))[signs != 0]
        return new

    def clamp_root(self, root: Mapping[int, Bounds], new: torch.Tensor) -> dict[int, Bounds]:
        """Clamp the newly folded neurons once at their breakpoint b: +1 gives l = max(l, b), -1 gives u = min(u, b)."""
        out = dict(root)
        for lid, layer in self.plan.layers.items():
            columns = new[layer.span]
            if not bool(columns.any()):
                continue
            neurons = layer.neurons[columns]
            signs = self.m[layer.span][columns]
            bounds = root[lid]
            lb, ub = bounds.lb.flatten().clone(), bounds.ub.flatten().clone()
            breaks = self.plan.col_break[layer.span][columns].to(lb)
            lb[neurons] = torch.where(signs > 0, lb[neurons].clamp(min=breaks), lb[neurons])
            ub[neurons] = torch.where(signs < 0, ub[neurons].clamp(max=breaks), ub[neurons])
            out[lid] = Bounds(lb.reshape(bounds.lb.shape), ub.reshape(bounds.ub.shape))
        return out

    def extend(self, rows: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Return the signed literal rows ``rows`` as c ∪ m, and the literals added."""
        if not self.version or not rows.shape[0]:
            return rows, 0
        literals = self.literals.to(rows.device)
        present = (rows[:, :, None] == literals).any(1)
        assert not bool((rows[:, :, None] == -literals).any()), (
            "CLIMB invariant violated: a core read after a fold opposes the plan row"
        )
        extra = literals.expand(rows.shape[0], -1).masked_fill(present, 0)
        return torch.cat((rows, extra), dim=1), int((~present).sum())
