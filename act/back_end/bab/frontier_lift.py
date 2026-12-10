# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Revision-keyed core matching and publication on frontier columns."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.profiler import record_function

from act.back_end.bab.branching.bounding import TopKBounding
from act.back_end.bab.frontier import PackedPhases
from act.back_end.bab.frontier_pool import SlabTopKBounding, SlotLift
from act.back_end.bab.node import SubproblemBatch, _state_spec_row_count

if TYPE_CHECKING:
    from act.back_end.bab.climb import ClimbSession, CoreLibrary
    from act.back_end.bab.frontier_columns import ColumnPlan
    from act.back_end.bab.frontier_fold import ColumnFold


@dataclass(frozen=True, slots=True)
class CoreTensor:
    """Snapshot the canonical antichain in root-column order."""

    C: torch.Tensor
    clen: torch.Tensor
    revision: int
    plan: ColumnPlan
    used: torch.Tensor
    """Columns some core assigns, plan columns included."""
    plan_version: int = 0

    @classmethod
    def build(cls, library: CoreLibrary, plan: ColumnPlan, fold: ColumnFold | None = None) -> CoreTensor:
        """Map packed literals directly to columns, with a sink for zero padding.

        Plan columns leave the matching: every row agrees with the plan row
        there (I3), so a core opposing it never applies and is dropped, and
        the plan literals of the others are always met.
        """
        columns = plan.col_literal.to(torch.long)
        packed = library.pack(columns.device)
        padding = packed == 0
        ids = packed.abs()
        # Nonzero literals must come from split columns. Out-of-range literals
        # cannot silently lose a condition and turn into a shorter proof.
        lookup = torch.cat((columns, columns.new_full((1,), torch.iinfo(torch.long).max)))
        target = torch.searchsorted(lookup, ids)
        valid = (padding | (lookup[target] == ids)).all(dim=1)
        target = torch.where(padding | ~valid[:, None], plan.padded_width, target)
        dense = torch.zeros((len(packed), plan.padded_width + 1), dtype=torch.int8, device=ids.device)
        dense.scatter_(1, target, packed.sign().to(torch.int8))
        length_dtype = torch.int16 if packed.shape[1] < 2**15 else torch.int32
        lengths = (~padding).sum(1, dtype=length_dtype)
        dense = dense[:, :-1]
        used = dense.ne(0).any(dim=0)
        if fold is None or not fold.version:
            return cls(dense.contiguous(), lengths.masked_fill(~valid, -1), library.revision, plan, used)
        kept = ~(dense * fold.m < 0).any(dim=1) | ~valid
        dense, lengths, valid = dense[kept].masked_fill(fold.folded, 0), lengths[kept], valid[kept]
        lengths = torch.where(valid, dense.ne(0).sum(1, dtype=length_dtype), -1)
        return cls(dense.contiguous(), lengths, library.revision, plan, used, fold.version)

    def close(
        self, signs: torch.Tensor, stale: torch.Tensor, chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return closed signs and the alive mask without a device-to-host read."""
        alive = torch.ones_like(stale)
        changed = stale
        width = self.C.shape[1]
        dtype = torch.float32 if max(width, len(self.C)) < 2**24 else torch.float64
        # A core forces at most once per row: its forced sign then opposes it.
        # One extra round detects a final discharge with no further write.
        for _ in range(min(width, len(self.C)) + 1):
            if signs.device.type == "cpu" and not bool(changed.any()):
                break
            work = signs.to(dtype)
            occupied = work.abs()
            discharged = torch.zeros_like(alive)
            positive = torch.zeros_like(signs, dtype=torch.bool)
            negative = torch.zeros_like(positive)
            for start in range(0, len(self.C), chunk_size):
                end = start + chunk_size
                core = self.C[start:end].to(dtype)
                lengths = self.clen[start:end].to(dtype)
                product = work @ core.T
                overlap = occupied @ core.abs().T
                discharged |= ((product == lengths) & (lengths >= 0)).any(dim=1)
                unit = ((product == overlap) & (overlap == lengths - 1) & changed[:, None]).to(dtype)
                # For a unit pair exactly one column in its support is open.
                # Vote over all support columns, then ignore occupied columns.
                positive |= (unit @ (core < 0).to(dtype)) > 0
                negative |= (unit @ (core > 0).to(dtype)) > 0
            opened = signs == 0
            conflict = (opened & positive & negative).any(dim=1)
            alive &= ~(changed & (discharged | conflict))
            writable = opened & (positive | negative) & (changed & alive)[:, None]
            signs = torch.where(writable, positive.to(torch.int8) - negative.to(torch.int8), signs)
            changed = writable.any(dim=1)
        return signs, alive

    def close_folded(
        self, signs: torch.Tensor, stale: torch.Tensor, chunk_size: int, fold: ColumnFold | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Close ``signs`` with the plan columns left out of the matching and kept as they are."""
        if not self.plan_version:
            return self.close(signs, stale, chunk_size)
        assert fold is not None
        closed, alive = self.close(signs.masked_fill(fold.folded, 0), stale, chunk_size)
        return torch.where(fold.folded, signs, closed), alive


class SlabLift:
    """Reuse the core snapshot until the canonical library revision changes."""

    def __init__(self, chunk_size: int) -> None:
        self.chunk_size = chunk_size
        self.core: CoreTensor | None = None

    def snapshot(self, session: ClimbSession, plan: ColumnPlan) -> CoreTensor:
        """The core snapshot of the current library revision and plan version."""
        fold = session.plan_fold
        version = fold.version if fold is not None else 0
        if (self.core is None or self.core.revision != session.library.revision or self.core.plan is not plan
                or self.core.plan_version != version):
            self.core = CoreTensor.build(session.library, plan, fold)
        return self.core

    @torch.no_grad()
    @record_function("climb::lift")
    def apply(
        self, session: ClimbSession, pool: TopKBounding, active: SubproblemBatch | None = None,
    ) -> tuple[SubproblemBatch | None, torch.Tensor] | None:
        """Lift pending and active columns together, then publish in original order."""
        if not isinstance(pool, SlabTopKBounding) or pool.slab is None:
            self.core = None
            return None
        started = time.perf_counter()
        slab = pool.slab
        revision = session.library.revision
        core = self.snapshot(session, slab.plan)
        count = len(pool)
        stale = slab.rev[pool.slots] < revision
        pending = torch.arange(count, device=slab.S.device)
        if slab.S.device.type == "cpu":
            pending = pending[stale]
            stale = stale[pending]
        signs = slab.S[pool.slots[pending]]
        pending_count = len(pending)
        work = stale
        if active is not None:
            signs = torch.cat((signs, slab._pack_signs(active)))
            active_rows = stale.new_ones(active.batch_size)
            # Active groups still contribute to the legacy layer schema and
            # counters, but already closed rows need no new mathematical work.
            active_stale = (active.propagation_revision < revision
                            if active.propagation_revision is not None else active_rows)
            work = torch.cat((stale, active_stale))
            stale = torch.cat((stale, active_rows))
        session.metrics.propagation_rows_skipped += count - pending_count
        if not len(signs):
            return active, pending

        closed, alive = core.close_folded(signs, work, self.chunk_size, session.plan_fold)
        writes = ((closed != signs).sum(dim=1) * alive).to(torch.int32)
        # One receipt at this scheduling boundary: survivors, counts, and any
        # layer that the legacy adapter would expose even with all-zero phases.
        used = (signs.ne(0) & stale[:, None]).any(dim=0) | core.used
        layers = slab.plan.layers
        receipt = torch.cat((
            (core.clen < 0).any().reshape(1).to(torch.int32),
            stale.to(torch.int32), alive.to(torch.int32), writes,
            torch.stack([used[layer.span].any() for layer in layers.values()]).to(torch.int32)
            if layers else writes[:0],
        )).tolist()
        invalid, *receipt = receipt
        assert not invalid, "CLIMB invariant violated: a core literal is outside the column plan"
        size = len(signs)
        checked, live, units = receipt[:size], receipt[size:2 * size], receipt[2 * size:3 * size]
        keys = [lid for lid, use in zip(layers, receipt[3 * size:3 * size + len(layers)], strict=True) if use]
        device = slab.S.device
        surviving = [i for i in range(pending_count) if checked[i] and live[i]]
        dropped = [i for i in range(pending_count) if not live[i]]
        selected = sum(checked[:pending_count])
        session.metrics.propagation_rows_skipped += pending_count - selected
        session.metrics.propagation_rows_scanned += sum(checked)
        session.metrics.prebound_discharged += len(dropped)
        session.metrics.unit_writes += sum(units)
        if session._tracks_contents and any(units):
            restricted = closed[writes > 0, :slab.plan.col_literal.numel()]
            session._note_fresh(restricted.to(torch.long) * slab.plan.col_literal)

        if selected:
            keep = torch.tensor(surviving, dtype=torch.long, device=device)
            drop = torch.tensor(dropped, dtype=torch.long, device=device)
            released = pool.slots[pending[drop]]
            if dropped:
                removed = set(pending[drop].tolist()) if device.type == "cpu" else set(dropped)
                remaining = [i for i in range(count) if i not in removed]
                order = pool.slots[torch.tensor(remaining, dtype=torch.long, device=device)]
            else:
                order = pool.slots
            specs = max(slab.sign_keys.values(), default=1)
            pool.publish_lift(SlotLift(
                pool.slots[pending[keep]], released, order,
                PackedPhases(closed[keep], {lid: slab.sign_keys.get(lid, specs) for lid in keys}),
                revision,
            ))

        keep = pending[:0]
        if active is not None:
            keep = torch.tensor(
                [i - pending_count for i in range(pending_count, size) if live[i]], dtype=torch.long, device=device,
            )
            session.metrics.presplit_discharged += active.batch_size - len(keep)
            phase_keys = {lid: value.shape[1] for lid, value in (active.split_signs or {}).items()}
            specs = _state_spec_row_count(active)
            for lid in keys:
                phase_keys.setdefault(lid, specs)
            active = slab.materialize(active.select(keep), PackedPhases(closed[pending_count + keep], phase_keys))
        session.metrics.propagate_time_s += time.perf_counter() - started
        return active, keep
