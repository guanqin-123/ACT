"""Compile one query's certified preactivation supports into sparse ReLU cuts."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import torch

from act.back_end.core import Bounds
from act.back_end.solver.solver_dual import RelationTerm, certification_tolerance


def output_support(c: torch.Tensor, lower: torch.Tensor, lo: torch.Tensor,
                   hi: torch.Tensor) -> torch.Tensor:
    """Bound c @ relu(z) given c @ z >= lower and a preactivation box.

    For every possible active subset T of the negative coefficients:
      c @ relu(z) >= sum_{i in T} c_i u_i
      c @ relu(z) >= lower - sum_{i negative outside T} c_i l_i
    since all positive terms can only increase. Take the better lower
    bound in each case, then the minimum across cases. No phase is assumed.
    """
    if c.ndim != 2 or c.shape[1] not in (2, 3):
        raise ValueError("expected pairs or triples")
    active = torch.tensor(list(product((False, True), repeat=c.shape[1])), device=c.device)
    neg = c.double().clamp(max=0)
    box = ((neg * hi.double())[:, None] * active).sum(-1)
    joint = lower.double()[:, None] - ((neg * lo.double())[:, None] * ~active).sum(-1)
    scale = (c.abs() * torch.maximum(lo.abs(), hi.abs())).sum(1) + lower.abs()
    return torch.maximum(box, joint).amin(1).to(c) - certification_tolerance(scale)


@dataclass(frozen=True)
class MultiNeuronTerm(RelationTerm):
    """For each root-valid c @ r >= b add lambda * (b - c @ r), lambda >= 0."""

    coefficients: dict[int, torch.Tensor]
    intercepts: dict[int, torch.Tensor]

    def apply(self, lid: int, nu: torch.Tensor, lam: torch.Tensor, M: int) -> torch.Tensor:
        # RelationTerm.apply assumes unit differences and zero intercept.
        # Discarding the shift of a signed cut can overstate the lower bound.
        raise ValueError("use contribution() to retain the multi-neuron intercept")

    def contribution(self, lid: int, nu: torch.Tensor, lam: torch.Tensor,
                     M: int) -> tuple[torch.Tensor, torch.Tensor]:
        indices = self.pairs[lid]
        start = self.offsets[lid]
        # Fixed-parameter replay can supply its own multipliers without
        # passing through the optimizer's nonnegative projection.
        values = lam[..., start:start + indices.shape[0]].to(nu).clamp_min(0)
        weights = values.expand(-1, M, -1).reshape(nu.shape[0], -1)
        adjustment = -weights.unsqueeze(2) * self.coefficients[lid]
        flat = nu.reshape(nu.shape[0], -1)
        updated = flat.index_add(1, indices.flatten(), adjustment.flatten(1))
        return updated.view_as(nu), (weights * self.intercepts[lid]).sum(1)


def compile_term(support: dict, root: dict[int, Bounds]) -> MultiNeuronTerm | None:
    """Keep only cuts improving the box. Zero-pad pairs to triple width."""
    pairs, offsets, coefficients, intercepts = {}, {}, {}, {}
    count = 0
    for lid, groups in support.items():
        pieces = []
        for idx, c, lb in groups:
            lo, hi = root[lid].lb.flatten()[idx], root[lid].ub.flatten()[idx]
            bound = output_support(c, lb, lo, hi)
            independent = (c.clamp(max=0) * hi.clamp(min=0)).sum(1)
            keep = (bound > independent) & torch.isfinite(bound)
            if bool(keep.any()):
                pad = (0, 3 - c.shape[1])
                pieces.append((torch.nn.functional.pad(idx[keep], pad),
                               torch.nn.functional.pad(c[keep], pad), bound[keep]))
        if pieces:
            pairs[lid], coefficients[lid], intercepts[lid] = (
                torch.cat(group) for group in zip(*pieces, strict=True))
            offsets[lid] = count
            count += pairs[lid].shape[0]
    return MultiNeuronTerm(pairs, offsets, count, coefficients, intercepts) if count else None
