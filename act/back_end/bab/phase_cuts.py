# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Objective-guided two- and three-neuron phase implications.

Certify a sparse signed row c @ z > 0 over the whole root on a ReLU layer's
preactivations z. In any descendant where all other terms are nonpositive,
the remaining term is strictly positive. Such a phase can be set before the
usual split-bound refresh and dual solve. Output sensitivities only *rank*
queries. No property row, branch, or numerical sample enters the proof.

Even a negative root lower bound can improve the interval of one neuron
after the signs of its neighbors change. Keep those rows in a sparse
per-instance cache and project them onto each descendant's own box.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from time import monotonic

import torch

from act.back_end.bab.climb_relations import _skip_reason
from act.back_end.bab.node import SubproblemBatch
from act.back_end.core import Bounds, Net
from act.back_end.solver.solver_dual import DualSolver, certification_tolerance
from act.config.config import DualConfig

Support = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _down(x: torch.Tensor) -> torch.Tensor:
    # Preserve nonfinite values for rejection. nextafter(+inf, -inf) alone
    # would turn an overflow into the largest finite value.
    return torch.where(torch.isfinite(x), torch.nextafter(x, torch.full_like(x, -torch.inf)), x)


@dataclass(frozen=True)
class _Projection:
    """Compact, three-column rows, zero-padding the binary rows."""

    neurons: torch.Tensor
    columns: torch.Tensor
    coeff: torch.Tensor
    lower: torch.Tensor

    @classmethod
    def compile(cls, groups: list[Support]) -> _Projection:
        ids, coeff, lower = zip(*groups, strict=True)
        columns = torch.cat([x if x.shape[1] == 3 else torch.cat((x, x[:, :1]), 1) for x in ids])
        neurons, indices = torch.unique(columns, return_inverse=True)
        weights = torch.cat([torch.nn.functional.pad(c, (0, 3 - c.shape[1])) for c in coeff])
        return cls(neurons, indices, weights.double(), torch.cat(lower).double()[:, None])

    def project(self, box: Bounds, signs: torch.Tensor) -> tuple[Bounds, torch.Tensor]:
        """Infer c_i z_i >= L - sum_{j != i} max(c_j z_j) independently per lane.

        Decrease the residual and the signed quotient after each operation.
        Never use sum - term to exclude one term: that would require a
        different rounding direction for the subtracted product.
        """
        lb, ub = box.lb.flatten(1), box.ub.flatten(1)
        before_lo = lb.index_select(1, self.neurons)
        before_hi = ub.index_select(1, self.neurons)
        phases = signs.index_select(2, self.neurons)
        lo = torch.where((phases > 0).all(1), before_lo.clamp_min(0), before_lo)
        hi = torch.where((phases < 0).all(1), before_hi.clamp_max(0), before_hi)
        c = self.coeff
        endpoint = torch.where(c > 0, hi[:, self.columns], lo[:, self.columns])
        # Upper product and sum bounds are the negations of downward bounds
        # on their negatives. FP64 also keeps all finite FP32 products normal.
        neg_max = _down(-c * endpoint.double())
        neg_others = _down(neg_max.roll(1, -1) + neg_max.roll(2, -1))
        residual = _down(self.lower + neg_others)
        signed = _down(residual / torch.where(c == 0, 1., c.abs()))
        if lo.dtype != torch.float64:
            signed = _down(signed.to(lo.dtype))
        valid = torch.isfinite(signed)
        lower = torch.where(valid & (c > 0), signed, -torch.inf)
        upper = torch.where(valid & (c < 0), -signed, torch.inf)
        targets = self.columns.flatten().expand(lo.shape[0], -1)
        new_lo = lo.scatter_reduce(1, targets, lower.flatten(1), "amax")
        new_hi = hi.scatter_reduce(1, targets, upper.flatten(1), "amin")
        # Contradictory lanes stay with the original solver. Install only
        # improvements over the ordinary branch sign clamp.
        improved = (new_lo <= new_hi) & ((new_lo > lo) | (new_hi < hi))
        lb = lb.index_copy(1, self.neurons, torch.where(improved, new_lo, before_lo))
        ub = ub.index_copy(1, self.neurons, torch.where(improved, new_hi, before_hi))
        return Bounds(lb.reshape_as(box.lb), ub.reshape_as(box.ub)), improved.count_nonzero()


@dataclass(frozen=True)
class _Clauses:
    """One layer, one arity. Columns index the compact table of touched neurons."""

    neurons: torch.Tensor
    columns: torch.Tensor
    polarity: torch.Tensor

    @classmethod
    def compile(cls, indices: torch.Tensor, coeff: torch.Tensor) -> _Clauses:
        neurons, columns = torch.unique(indices, return_inverse=True)
        return cls(neurons, columns, coeff.sign())

    def propagate(self, signs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Signs common to every specification row describe the lane's geometry.
        old = signs.index_select(2, self.neurons)
        phase = old[:, 0]
        if old.shape[1] > 1:
            phase = torch.where((old == phase[:, None]).all(1), phase, 0)
        terms = phase[:, self.columns] * self.polarity
        unit = (terms < 0).sum(-1, keepdim=True) == self.columns.shape[1] - 1
        proposals = torch.where(unit & (terms == 0), self.polarity, 0).flatten(1)
        targets = self.columns.flatten().expand(phase.shape[0], -1)
        # Keep existing assignments even in contradictory regions. Opposing
        # simultaneous proposals cancel. No row is discarded by this pass.
        positive = torch.zeros_like(phase).scatter_reduce_(1, targets, proposals, "amax")
        negative = torch.zeros_like(phase).scatter_reduce_(1, targets, proposals, "amin")
        delta = torch.where((old == 0).all(1), positive + negative, 0)
        out = signs.index_copy(2, self.neurons, old + delta[:, None])
        return out, delta.count_nonzero()


@dataclass
class PhaseCuts:
    layers: dict[int, list[_Clauses]] = field(default_factory=dict)
    support: dict[int, list[Support]] = field(default_factory=dict)
    _projection: dict[int, _Projection] = field(default_factory=dict)
    candidates: int = 0
    seconds: float = 0.
    oom: bool = False
    _forced: torch.Tensor | None = None
    _tightened: torch.Tensor | None = None

    def tighten(
        self, bounds: dict[int, Bounds], split_signs: dict[int, torch.Tensor] | None,
    ) -> dict[int, Bounds]:
        """One pass on layers with splits. Cache only root rows, never lane intervals."""
        if not self.support or not split_signs:
            return bounds
        out = dict(bounds)
        for lid, signs in split_signs.items():
            if lid not in self.support or lid not in bounds:
                continue
            if lid not in self._projection:
                self._projection[lid] = _Projection.compile(self.support[lid])
            out[lid], count = self._projection[lid].project(bounds[lid], signs)
            self._tightened = count if self._tightened is None else self._tightened + count
        return out

    def apply(self, batch: SubproblemBatch) -> SubproblemBatch:
        """One bounded propagation pass. Never modify a popped rollback batch."""
        if not self.layers or not batch.split_signs:
            return batch
        signs = dict(batch.split_signs)
        for lid, groups in self.layers.items():
            if lid in signs:
                for clauses in groups:
                    signs[lid], forced = clauses.propagate(signs[lid])
                    self._forced = forced if self._forced is None else self._forced + forced
        return replace(batch, split_signs=signs)

    def metadata(self) -> dict[str, int | float | bool]:
        return {
            "phase_cut_queries": self.candidates,
            "phase_cut_pairs": self._count(2),
            "phase_cut_triples": self._count(3),
            "phase_cut_search_s": self.seconds,
            "phase_cut_search_oom": self.oom,
            # Diagnostic count includes waves that were later retried.
            "phase_cut_propagations": 0 if self._forced is None else int(self._forced),
            "multi_bound_rows": sum(len(cols) for groups in self.support.values() for cols, _, _ in groups),
            "multi_bound_tightenings": 0 if self._tightened is None else int(self._tightened),
        }

    def _count(self, arity: int) -> int:
        return sum(c.columns.shape[0] for groups in self.layers.values()
                   for c in groups if c.columns.shape[1] == arity)


def _candidates(
    bounds: Bounds, nu: torch.Tensor, keep: torch.Tensor | None, cap: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Shortlist sensitive unstable neurons, then rank signed rows by center gap."""
    lo, hi = bounds.lb.flatten(), bounds.ub.flatten()
    width = hi - lo
    unstable = torch.where((lo < 0) & (hi > 0) & torch.isfinite(width))[0]
    if unstable.numel() < 2:
        return []
    scores = nu.detach().reshape(-1, lo.numel())
    if keep is not None:
        scores = scores.index_select(0, keep)
    area = -lo * hi / width
    relevance = (area * scores.abs().amax(0)).nan_to_num()[unstable]
    order = relevance.topk(min(24, unstable.numel())).indices
    ids = unstable[order]
    impact = relevance[order]
    impact = impact / impact.max().clamp_min(torch.finfo(lo.dtype).tiny)
    offset = (hi + lo)[ids] / width[ids]
    # For both relative polarities orient the row toward positive center
    # value. Equalize interval widths to detect scaled copies and negations.
    pair = torch.triu_indices(ids.numel(), ids.numel(), 1, device=lo.device).T
    pair = pair.repeat(2, 1)
    polarity = torch.ones_like(pair, dtype=lo.dtype)
    polarity[pair.shape[0] // 2:, 1] = -1
    center = (offset[pair] * polarity).sum(1)
    polarity = torch.where(center[:, None] < 0, -polarity, polarity)
    widths = width[ids[pair]]
    coeff = polarity * widths.amin(1, keepdim=True) / widths
    rank = center.abs() * (1 + impact[pair].sum(1))

    groups = []
    triple_count = 0
    if ids.numel() >= 3 and cap >= 4:
        triple = torch.tensor(list(combinations(range(min(ids.numel(), 8)), 3)),
                              device=lo.device, dtype=torch.long)
        triple_count = min(cap // 4, triple.shape[0])
        strength = offset[triple].abs().sum(1) * (1 + impact[triple].sum(1))
        triple = triple[strength.topk(triple_count).indices]
        triple_coeff = torch.where(offset[triple] < 0, -1., 1.).to(lo)
        groups.append((ids[triple], triple_coeff))
    selected = rank.topk(min(cap - triple_count, rank.numel())).indices
    return [(ids[pair[selected]], coeff[selected]), *groups]


def _prove_layer(
    net: Net, lid: int, root: dict[int, Bounds], nu: torch.Tensor, keep: torch.Tensor | None,
    cap: int, deadline: float, dual: DualConfig, result: PhaseCuts,
) -> None:
    bounds = root[lid]
    groups = _candidates(bounds, nu, keep, cap)
    if not groups:
        return
    rows = torch.cat([bounds.lb.new_zeros((len(cols), bounds.lb.numel())).scatter_(1, cols, coeff)
                      for cols, coeff in groups])
    left = deadline - monotonic()
    if left <= 0:
        return
    policy = replace(dual, max_time=min(left, dual.max_time) if dual.max_time > 0 else left)
    lower = DualSolver()._certify_refine_rows(
        net, root, rows, rows.shape[0], net.preds[lid][0], 2, dual_config=policy,
    ).margins.detach()
    result.candidates += rows.shape[0]
    scale = torch.maximum(bounds.lb.abs(), bounds.ub.abs()).flatten()
    for (cols, coeff), margin in zip(groups, lower.split([len(c) for c, _ in groups]), strict=True):
        reference = (scale[cols] * coeff.abs()).sum(1)
        # Apply ACT's native certification band before caching *any* row,
        # including those whose lower bound is negative.
        safe = _down(margin - certification_tolerance(reference))
        lo, hi = bounds.lb.flatten()[cols], bounds.ub.flatten()[cols]
        trivial = (coeff * torch.where(coeff > 0, lo, hi)).sum(1)
        # A conflicting result is evidence of a numerical inconsistency.
        # Discard it rather than propagating a vacuous root implication.
        upper = (coeff * torch.where(coeff > 0, hi, lo)).sum(1)
        useful = (torch.isfinite(safe) & (safe > trivial) & (safe <= upper)
                  & torch.isfinite(coeff).all(1) & (coeff != 0).all(1))
        if bool(useful.any()):
            result.support.setdefault(lid, []).append((cols[useful], coeff[useful], safe[useful]))
        proved = useful & (safe > 0)
        if bool(proved.any()):
            result.layers.setdefault(lid, []).append(_Clauses.compile(cols[proved], coeff[proved]))


def find_phase_cuts(
    net: Net, root: dict[int, Bounds], nu: dict[int, torch.Tensor],
    keep: torch.Tensor | None, dual: DualConfig, *, cap: int, max_tensor_mib: float,
    time_cap: float,
) -> PhaseCuts:
    """Optional presolve work, with a small share of the remaining root budget."""
    started = monotonic()
    deadline = started + min(2., time_cap * .1)
    result = PhaseCuts()
    cap, _ = DualSolver._refinement_chunks(root, min(cap, 128), 1, max_tensor_mib, 2)
    if cap:
        for lid, sensitivity in nu.items():
            if monotonic() >= deadline:
                break
            if lid not in root or _skip_reason(net, lid, root) is not None:
                continue
            try:
                _prove_layer(net, lid, root, sensitivity, keep, cap, deadline, dual, result)
            except torch.cuda.OutOfMemoryError:
                # Completed clauses are independent. No solver or frontier
                # state has been changed by this optional search.
                result.oom = True
                break
    result.seconds = monotonic() - started
    return result
