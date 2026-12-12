# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""TopK scheduling over compact frontier slots."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch.profiler import record_function

from act.back_end.bab.branching.bounding import DiverseTopKBounding, TopKBounding, _advance_order_schedule
from act.back_end.bab.frontier import PackedPhases, TensorFrontier
from act.back_end.bab.node import SubproblemBatch

if TYPE_CHECKING:
    from act.back_end.bab.frontier_memory import FrontierMemoryPlanner


@dataclass(frozen=True, slots=True)
class SlotUndo:
    """Prior values of the fields a change wrote at ``slots``, and the slots it released."""

    slots: torch.Tensor
    fields: dict[str, torch.Tensor]
    released: torch.Tensor


@dataclass
class SlabCheckpoint:
    """Keep a slot map and an undo log of rewritten rows, not the whole payload."""

    slab: TensorFrontier
    order: torch.Tensor
    nfree: int
    capacity: int
    sign_keys: dict[int, int]
    undo: list[SlotUndo] = field(default_factory=list)
    deferred: list[torch.Tensor] = field(default_factory=list)
    """Slots released during the wave; they reach the free stack only when it commits."""

    def tensors(self) -> Iterator[torch.Tensor]:
        for entry in self.undo:
            yield from (entry.slots, *entry.fields.values(), entry.released)
        yield from self.deferred


@dataclass(frozen=True, slots=True)
class SlotLift:
    """A pending Lift update ready to publish in pool order."""

    survivors: torch.Tensor
    dropped: torch.Tensor
    order: torch.Tensor
    phases: PackedPhases
    revision: int


class SlabTopKBounding(DiverseTopKBounding):
    """Use compact pending rows until the planner needs ordinary offload."""

    def __init__(
        self, base: TopKBounding, slab: TensorFrontier, planner: FrontierMemoryPlanner, *, search_limit: int,
        revision: Callable[[], int] | None = None,
    ) -> None:
        super().__init__(base.order, base.select_probe, k=base.k)
        self.climb_copies = base.climb_copies
        self.diverse = isinstance(base, DiverseTopKBounding)
        self.slab: TensorFrontier | None = slab
        self.slots = slab.free.new_empty(0, dtype=torch.long)
        self.transaction: SlabCheckpoint | None = None
        self.planner = planner
        self.search_limit = search_limit
        self.row_bytes = slab.shape.row_bytes(slab.plan)
        self.initial_capacity = self.peak_capacity = slab.capacity
        self.growth_events = self.overflow_count = 0
        # The core revision that stamps changed rows when the slab keeps stamps.
        self.revision = revision
        # Slots of the last pop; released, but not reused before the wave's merge.
        self.popped = self.slots

    def __len__(self) -> int:
        return self.slots.numel() if self.slab is not None else super().__len__()

    def _resident_batch(self) -> SubproblemBatch | None:
        if self.slab is None:
            return super()._resident_batch()
        return self.slab.batch(self.slots) if len(self) else None

    def view_all(self) -> SubproblemBatch:
        if self.slab is None:
            return super().view_all()
        if not len(self):
            raise IndexError("view of empty pool")
        return self.slab.batch(self.slots)

    def node_ids(self) -> list[int]:
        slab = self.slab
        if slab is None:
            return super().node_ids()
        return slab.node_id[self.slots].tolist() if slab.shape.provenance else []

    def resident_tensors(self) -> Iterator[torch.Tensor]:
        if self.slab is None:
            yield from super().resident_tensors()
        else:
            yield from (tensor for _, tensor in self.slab.tensors())
            yield self.slots

    def _convert(self, device: torch.device | str) -> None:
        """Publish a lossless legacy pool before releasing the allocation."""
        if self.slab is not None:
            current = self._resident_batch()
            staged = current.to(device) if current is not None else None
            self._assign(staged)
            self.slab = None

    def to(self, device: torch.device | str) -> None:
        if self.slab is None:
            super().to(device)
        else:
            self._convert(device)

    def drop_warm_state(self) -> None:
        if self.slab is not None:
            self._convert(self.slots.device)
        super().drop_warm_state()

    def projected_push_bytes(self, batch: SubproblemBatch) -> int:
        slab = self.slab
        if slab is not None and len(batch) <= slab.nfree and slab.can_store(batch):
            return 2 * len(batch) * self.row_bytes
        if slab is not None:
            return self.storage_bytes() + 2 * (len(self) + len(batch)) * (
                self.row_bytes + 2 * batch.input_dim * batch.lb.element_size()
            )
        return super().projected_push_bytes(batch)

    def reserve(self, batch: SubproblemBatch) -> None:
        """Grow for a compatible push, or leave it to the existing overflow path."""
        slab = self.slab
        if slab is None or len(batch) <= slab.nfree or not slab.can_store(batch):
            return
        required = slab.capacity - slab.nfree + len(batch)
        copied = self.planner.grow_slab(slab, required, self.search_limit)
        if copied is None:
            self.overflow_count += 1
            return
        self.peak_capacity = slab.capacity
        self.growth_events += 1
        if self.climb_copies is not None:
            self.climb_copies.copied += copied

    def slab_metadata(self) -> dict[str, int]:
        return {
            "climb_slab_initial_capacity": self.initial_capacity,
            "climb_slab_peak_capacity": self.peak_capacity,
            "climb_slab_growth_events": self.growth_events,
            "climb_slab_overflow_count": self.overflow_count,
            "climb_slab_bytes_per_row": self.row_bytes,
        }

    def begin_transaction(self) -> SubproblemBatch | SlabCheckpoint | None:
        self.commit_transaction()
        slab = self.slab
        if slab is None:
            return super().checkpoint()
        self.transaction = SlabCheckpoint(slab, self.slots, slab.nfree, slab.capacity, dict(slab.sign_keys))
        return self.transaction

    def commit_transaction(self) -> None:
        """Close the wave's transaction; the slots it released become reusable."""
        transaction, self.transaction = self.transaction, None
        if transaction is not None and self.slab is transaction.slab:
            for slots in transaction.deferred:
                transaction.slab.return_slots(slots)

    def release(self, slots: torch.Tensor) -> None:
        """Drop slots from the frontier.

        Inside a transaction they leave the frontier but not the occupied set: a
        push in the same wave cannot reuse them, so a rollback that marks them
        live again finds their rows intact.
        """
        slab = self.slab
        assert slab is not None, "CLIMB invariant violated: releasing slots without a slab"
        if self.transaction is None:
            slab.release(slots)
            return
        slab.live[slots] = False
        self.transaction.deferred.append(slots)

    def frontier_lower_bound(self) -> float | None:
        slab = self.slab
        if slab is not None:
            return float(slab.lower_bound[self.slots].min()) if len(self) else None
        return float(self._lower_bound.min()) if self._lower_bound is not None else None

    def restore(self, state: SubproblemBatch | SlabCheckpoint | None) -> None:
        self.transaction = None
        match state:
            case SlabCheckpoint():
                slab = state.slab
                for entry in reversed(state.undo):
                    for name, values in entry.fields.items():
                        getattr(slab, name)[entry.slots] = values
                    slab.live[entry.released] = True
                slab.nfree = state.nfree + slab.capacity - state.capacity
                slab.sign_keys = state.sign_keys
                self.slab, self.slots = slab, state.order
                self._assign(None)
            case SubproblemBatch() | None:
                self.slab = None
                super().restore(state)

    @record_function("climb::pool")
    def push(self, batch: SubproblemBatch, phases: PackedPhases | None = None) -> None:
        if not len(batch):
            return
        if not self.planner.active:
            self.reserve(batch)
        slab = self.slab
        if slab is None or len(batch) > slab.nfree or not slab.can_store(batch):
            if phases is not None:
                assert slab is not None, "CLIMB invariant violated: packed signs lost their plan"
                batch = slab.materialize(batch, phases)
            if slab is not None:
                self._convert(batch.lb.device)
            super().push(batch)
            return
        slots = slab.stage(batch, phases)
        self.stamp(slots)
        order = torch.cat((self.slots, slots))
        slab.publish(batch, slots, phases)
        self.slots = order
        if self.climb_copies is not None:
            self.climb_copies.copied += len(batch) * self.row_bytes
            self.observe_climb_storage()

    def pop_slots(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank slot indices in legacy order, including its annealing tick."""
        slab = self.slab
        assert slab is not None
        if not len(self):
            raise IndexError("pop from empty pool")
        count = min(size, len(self), self.k if self.k else len(self))
        if count == len(self):
            return self.slots, self.slots[:0]
        order = copy(self.order)
        _advance_order_schedule(order)
        priority = order(slab.depth[self.slots].to(torch.long), slab.lower_bound[self.slots])
        selected, remaining = self._select_indices(torch.argsort(priority, descending=True), count)
        return self.slots[selected], self.slots[remaining]

    def _select_indices(self, order: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.diverse:
            return super()._select_indices(order, n)
        return TopKBounding._select_indices(self, order, n)

    def _split_sign_signatures(self) -> list[tuple[int, ...]] | None:
        slab = self.slab
        if slab is None:
            return super()._split_sign_signatures()
        return [tuple(row) for row in slab.S[self.slots].tolist()] if slab.sign_keys else None

    @record_function("climb::pool")
    def pop(self, batch_size: int = 1) -> SubproblemBatch:
        slab = self.slab
        if slab is None:
            return super().pop(batch_size)
        selected, remaining = self.pop_slots(batch_size)
        result = slab.batch(selected)
        if self.select_probe is not None:
            self.select_probe(result)
        slab.release(selected)
        self.popped = selected
        self.slots = remaining
        if not len(self):
            slab.reset_schema()
        _advance_order_schedule(self.order)
        if self.climb_copies is not None:
            self.climb_copies.copy(result)
        return result

    def evict_to(self, cap: int) -> int:
        slab = self.slab
        if slab is None:
            return super().evict_to(cap)
        if len(self) <= cap:
            return 0
        count = len(self) - cap
        if cap:
            priorities = self.order(slab.depth[self.slots].to(torch.long), slab.lower_bound[self.slots])
            ranked = self.slots[torch.argsort(priorities, descending=True)]
        else:
            ranked = self.slots
        slab.release(ranked[cap:])
        self.slots = ranked[:cap]
        if not cap:
            slab.reset_schema()
        return count

    @record_function("climb::pool")
    def propagation_batch(self, revision: int) -> tuple[torch.Tensor, SubproblemBatch] | None:
        slab = self.slab
        if slab is None:
            return super().propagation_batch(revision)
        stale = torch.where(slab.rev[self.slots] != revision)[0]
        if not stale.numel():
            return None
        batch = slab.batch(self.slots[stale], warm=False)
        if self.climb_copies is not None:
            self.climb_copies.copy(batch)
        return stale, batch

    @record_function("climb::pool")
    def apply_propagation(
        self, selected: torch.Tensor, kept: torch.Tensor,
        propagated: SubproblemBatch, revision: int,
    ) -> None:
        slab = self.slab
        if slab is None:
            super().apply_propagation(selected, kept, propagated, revision)
            return
        survivors = self.slots[selected[kept]]
        dropped = self.slots[:0]
        remaining = self.slots
        if survivors.numel() != selected.numel():
            alive = torch.ones(len(self), dtype=torch.bool, device=self.slots.device)
            alive[selected] = False
            removed = torch.ones_like(selected, dtype=torch.bool)
            removed[kept] = False
            dropped = self.slots[selected[removed]]
            alive[selected[kept]] = True
            remaining = self.slots[alive]
        phases = PackedPhases(slab._pack_signs(propagated), {
            lid: value.shape[1] for lid, value in (propagated.split_signs or {}).items()
        })
        self.publish_lift(SlotLift(survivors, dropped, remaining, phases, revision))

    def publish_lift(self, update: SlotLift) -> None:
        """Install signs and revisions through the same rollback path as legacy Lift."""
        slab = self.slab
        assert slab is not None
        survivors, dropped = update.survivors, update.dropped
        self.journal(survivors, ("S", "rev"), dropped)
        self.release(dropped)
        if slab.shape.stamps:
            self.stamp(survivors[(slab.S[survivors] != update.phases.signs).any(1)])
        slab.S[survivors] = update.phases.signs
        slab.rev[survivors] = update.revision
        for lid, rows in update.phases.keys.items():
            slab.sign_keys[lid] = max(slab.sign_keys.get(lid, 1), rows)
        self.slots = update.order
        if self.climb_copies is not None:
            self.climb_copies.copied += update.phases.signs.numel() + 4 * survivors.numel()

    def journal(self, slots: torch.Tensor, names: tuple[str, ...], released: torch.Tensor) -> None:
        """Log the rows about to be rewritten, so a failed wave can restore them."""
        slab = self.slab
        if self.transaction is None or slab is None:
            return
        if slab.shape.stamps:
            names = (*names, "stamp")
        self.transaction.undo.append(SlotUndo(slots, {name: getattr(slab, name)[slots] for name in names}, released))

    def stamp(self, slots: torch.Tensor) -> None:
        """Record that these rows' signs changed at the current core revision."""
        slab = self.slab
        if slab is not None and slab.shape.stamps:
            assert self.revision is not None, "CLIMB invariant violated: stamped slab without a core revision"
            slab.stamp[slots] = self.revision()

    def replace_all(self, batch: SubproblemBatch) -> None:
        """Legacy merge output: leave the slab for the compatibility pool."""
        super().replace_all(batch)
        self.slab = None

    def observe_climb_storage(self) -> None:
        slab = self.slab
        if slab is None:
            super().observe_climb_storage()
        elif self.climb_copies is not None:
            for name, tensor in slab.tensors():
                size = tensor.numel() * tensor.element_size() / slab.capacity
                for peak in (self.climb_copies.peak_by_field, self.climb_copies.wave_by_field):
                    peak[name] = max(peak.get(name, 0), size)
