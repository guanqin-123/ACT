# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Merge complementary rows on frontier columns, rewriting slab slots in place."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from act.back_end.bab.branching.bounding import TopKBounding
from act.back_end.bab.climb import (
    _canonical_rows, _drop_released_eta, _merge_frontier, _RevisionGuard, _UndoGuard,
)
from act.back_end.bab.frontier import PackedPhases
from act.back_end.bab.frontier_pool import SlabTopKBounding
from act.back_end.bab.node import SubproblemBatch, _concat_decisions, _concat_optional_tensor

if TYPE_CHECKING:
    from act.back_end.bab.climb import ClimbSession

_REWRITTEN = ("S", "rev", "eta", "depth", "lower_bound", "parent_margins", "decisions", "node_id", "parent_id")


class SlabMerge:
    """Merge pending slab rows and this wave's active rows to a fixed point."""

    @torch.no_grad()
    def apply(
        self, session: ClimbSession, pool: TopKBounding, active: SubproblemBatch | None,
    ) -> tuple[SubproblemBatch | None, torch.Tensor] | None:
        """Same pairs and unions as the legacy merge; None when the pool has no slab."""
        if not isinstance(pool, SlabTopKBounding) or pool.slab is None:
            return None
        slab = pool.slab
        assert slab.shape.provenance, "CLIMB invariant violated: merge without row provenance"
        width = slab.plan.col_literal.numel()
        n_pending = len(pool)
        n_active = active.batch_size if active is not None else 0
        keep_active = torch.arange(n_active, device=slab.S.device)
        if not n_pending + n_active:
            session._merge_armed = False
            return active, keep_active

        slots = pool.slots
        signs = slab.S[slots, :width]
        # Pending slab rows are root-box rows (TensorFrontier.can_store refuses others), so all
        # are on the root domain. The pairing itself is _merge_frontier, shared with the legacy
        # merge; this path only gathers slab rows and writes the result back to their slots.
        eligible = torch.ones(n_pending, dtype=torch.bool, device=signs.device)
        depths = slab.depth[slots].to(torch.long)
        decisions = slab.decisions[slots, :slab.decision_width].to(torch.long)
        node_ids, parent_ids = slab.node_id[slots], slab.parent_id[slots]
        lower, margins = slab.lower_bound[slots], slab.parent_margins[slots]
        if active is not None and n_active:
            signs = torch.cat((signs, slab._pack_signs(active)[:, :width]))
            eligible = torch.cat((eligible, session._on_root_domain(active)))
            depths = torch.cat((depths, active.depths))
            decisions = _concat_decisions(decisions, active.decision_literals)
            node_ids = _concat_optional_tensor(node_ids, active.node_id)
            parent_ids = _concat_optional_tensor(parent_ids, active.parent_id)
            lower = _concat_optional_tensor(lower, active.lower_bound, n_pending, n_active)
            margins = _concat_optional_tensor(margins, active.parent_margins, n_pending, n_active)
        # Only columns some row assigns take part, in literal order, as in the legacy path.
        used = torch.where(signs.ne(0).any(0))[0]
        dense = signs[:, used]
        variables = slab.plan.col_literal[used].to(torch.long) - 1
        revision = session.library.revision
        guard = (
            _UndoGuard(
                session._bounded_unresolved,
                session._fresh_rows.contains(_canonical_rows(dense.to(torch.long) * (variables + 1))),
                variables,
            ) if session._merge_guard == "undo"
            else _RevisionGuard(self._stamps(pool, active, signs[n_pending:], revision), revision)
        )
        plan = _merge_frontier(dense, eligible, guard, depths, decisions, node_ids, parent_ids, lower, margins)
        if not plan.pairs:
            session._merge_armed = False
            return active, keep_active
        assert plan.decisions is not None and plan.node_ids is not None and plan.parent_ids is not None
        assert plan.lower_bounds is not None and plan.parent_margins is not None

        rows = torch.where(plan.alive & plan.merged)[0]
        merged_signs = slab.S.new_zeros((rows.numel(), slab.S.shape[1]))
        merged_signs[:, used] = plan.signs[rows]
        own = rows < n_pending
        mine, theirs = rows[own], rows[~own]
        rewritten = slots[mine]
        released = slots[~plan.alive[:n_pending]]
        # Released slots stay off the free stack until the wave commits, so the
        # children pushed below cannot overwrite a row a failed wave restores.
        pool.journal(rewritten, _REWRITTEN, released)
        pool.release(released)
        slab.S[rewritten] = merged_signs[own]
        slab.eta[rewritten] = slab.eta[rewritten] * slab.S[rewritten].ne(0).unsqueeze(1).to(slab.eta)
        slab.rev[rewritten] = -1
        slab.depth[rewritten] = plan.depths[mine].to(slab.depth)
        slab.lower_bound[rewritten] = plan.lower_bounds[mine].to(slab.lower_bound)
        slab.parent_margins[rewritten] = plan.parent_margins[mine].to(slab.parent_margins)
        assert plan.decisions.shape[1] <= slab.shape.decisions, "CLIMB invariant violated: slab decision width exceeded"
        slab.decisions[rewritten] = 0
        slab.decisions[rewritten, :plan.decisions.shape[1]] = plan.decisions[mine].to(slab.decisions)
        slab.node_id[rewritten] = plan.node_ids[mine]
        slab.parent_id[rewritten] = plan.parent_ids[mine]
        pool.stamp(rewritten)
        if pool.climb_copies is not None:
            pool.climb_copies.copied += rewritten.numel() * pool.row_bytes
        untouched = plan.alive & ~plan.merged
        pool.slots = torch.cat((slots[untouched[:n_pending]], rewritten))

        if theirs.numel():
            assert active is not None
            # A union keeps its constituent's optimizer state, as in the legacy merge.
            part = slab.materialize(active.select(theirs - n_pending), PackedPhases(
                merged_signs[~own], {lid: value.shape[1] for lid, value in (active.split_signs or {}).items()},
            ))
            _drop_released_eta(part)
            part.depths = plan.depths[theirs]
            part.decision_literals = plan.decisions[theirs]
            part.node_id, part.parent_id = plan.node_ids[theirs], plan.parent_ids[theirs]
            part.propagation_revision = None
            part.lower_bound, part.parent_margins = plan.lower_bounds[theirs], plan.parent_margins[theirs]
            pool.push(part)
        if active is not None:
            keep_active = torch.where(untouched[n_pending:])[0]
            active = active.select(keep_active)
        session._commit_merge(plan, rows)
        return active, keep_active

    @staticmethod
    def _stamps(
        pool: SlabTopKBounding, active: SubproblemBatch | None, active_signs: torch.Tensor, revision: int,
    ) -> torch.Tensor:
        """Pending rows carry stamps; an active row takes its popped slot's, or now if Lift wrote it."""
        slab = pool.slab
        assert slab is not None
        stamps = slab.stamp[pool.slots]
        if active is None or not active.batch_size:
            return stamps
        assert active.node_id is not None
        popped_ids, order = slab.node_id[pool.popped].sort()
        found = torch.searchsorted(popped_ids, active.node_id).clamp(max=max(popped_ids.numel() - 1, 0))
        source = pool.popped[order[found]]
        assert bool((slab.node_id[source] == active.node_id).all()), (
            "CLIMB invariant violated: an active row has no popped slot"
        )
        written = (slab.S[source, :active_signs.shape[1]] != active_signs).any(1)
        return torch.cat((stamps, torch.where(written, revision, slab.stamp[source])))
