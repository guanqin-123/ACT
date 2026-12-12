# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Wave blocks: one popped wave bounded in B blocks, each lifted against the cores of two blocks back."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.profiler import record_function

from act.back_end.bab.frontier import PackedPhases, TensorFrontier
from act.back_end.bab.node import SubproblemBatch, _state_spec_row_count

if TYPE_CHECKING:
    from act.back_end.bab.climb import ClimbSession
    from act.back_end.bab.frontier_lift import CoreTensor


@dataclass(frozen=True, slots=True)
class _BlockLift:
    """A launched Lift of one held block: device results and the event that publishes them."""

    core: CoreTensor
    closed: torch.Tensor
    alive: torch.Tensor
    done: torch.cuda.Event | None


class WaveBlocks:
    """Hold the later blocks of a popped wave and lift each one at a fixed lag.

    Block b is lifted against the cores as they stood after block b - 2: the
    Lift of block b + 1 is launched when block b starts, after block b - 1 has
    appended its cores. Blocks 0 and 1 meet the wave-start cores, which the
    pre-pop Lift has already applied. Rows a Lift removes are never bounded.
    The schedule is the same with and without overlap; overlap only launches
    the Lift on a second CUDA stream, so it runs while the block before it is
    bounded, and an event orders it after the cores it reads.
    """

    def __init__(self, blocks: int, overlap: bool, device: torch.device) -> None:
        self.blocks = blocks
        self.stream = torch.cuda.Stream(device) if overlap and device.type == "cuda" else None
        self._held: list[SubproblemBatch] = []
        self._lifts: list[_BlockLift | None] = []

    @property
    def pending(self) -> bool:
        return bool(self._held)

    @property
    def held_rows(self) -> int:
        return sum(len(rows) for rows in self._held)

    def split(self, wave: SubproblemBatch) -> SubproblemBatch:
        """Keep blocks 1..B-1 of a popped wave, in pop order, and return block 0."""
        parts = [part for part in torch.arange(len(wave), device=wave.lb.device).tensor_split(self.blocks)
                 if part.numel()]
        if len(parts) == 1:
            return wave
        self._held = [wave.select(part) for part in parts[1:]]
        self._lifts = [None] * len(self._held)
        return wave.select(parts[0])

    def drop_lifts(self) -> None:
        """Forget every pending Lift after a failed wave; the held rows are kept and bounded unlifted."""
        self._lifts = [None] * len(self._lifts)

    def drain(self) -> list[SubproblemBatch]:
        """Hand back every held block unbounded, e.g. to requeue a failed wave."""
        held, self._held, self._lifts = self._held, [], []
        return held

    def next(self, session: ClimbSession, slab: TensorFrontier | None) -> SubproblemBatch:
        """Launch the following block's Lift against the cores now, then return this block's survivors."""
        if len(self._held) > 1 and slab is not None:
            core = session.block_cores(slab)
            if core is not None:
                self._lifts[1] = self._launch(session, slab, self._held[1], core)
        rows, lift = self._held[0], self._lifts[0]
        if lift is not None:
            assert slab is not None, "CLIMB invariant violated: a block Lift outlived its slab"
            # _collect allocates: the block leaves the held queue only once it succeeded, so an
            # out-of-memory failure leaves its rows held for the retry (or counted as remaining).
            rows = self._collect(session, slab, rows, lift)
        del self._held[0], self._lifts[0]
        return rows

    @record_function("climb::block_lift")
    def _launch(
        self, session: ClimbSession, slab: TensorFrontier, rows: SubproblemBatch, core: CoreTensor,
    ) -> _BlockLift:
        stream = self.stream
        if stream is not None:
            # The rows and the core snapshot were written on the compute stream.
            stream.wait_stream(torch.cuda.current_stream(stream.device))
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            signs = slab._pack_signs(rows)
            work = torch.ones(len(rows), dtype=torch.bool, device=signs.device)
            closed, alive = core.close_folded(signs, work, session.lift_chunk, session.plan_fold)
            done = torch.cuda.Event() if stream is not None else None
            if done is not None:
                done.record(stream)
        session.metrics.wave_block_lifts += 1
        return _BlockLift(core, closed, alive, done)

    @record_function("climb::block_lift")
    def _collect(
        self, session: ClimbSession, slab: TensorFrontier, rows: SubproblemBatch, lift: _BlockLift,
    ) -> SubproblemBatch:
        closed, alive = lift.closed, lift.alive
        if lift.done is not None:
            compute = torch.cuda.current_stream(closed.device)
            compute.wait_event(lift.done)
            closed.record_stream(compute)
            alive.record_stream(compute)
        signs = slab._pack_signs(rows)
        writes = ((closed != signs).sum(dim=1) * alive).to(torch.int32)
        layers = slab.plan.layers
        used = closed.ne(0).any(dim=0)
        # The block's one host read: survivors, writes and the layers its signs now touch.
        receipt = torch.cat((
            (lift.core.clen < 0).any().reshape(1).to(torch.int32), alive.to(torch.int32), writes,
            torch.stack([used[layer.span].any() for layer in layers.values()]).to(torch.int32)
            if layers else writes[:0],
        )).tolist()
        invalid, *receipt = receipt
        assert not invalid, "CLIMB invariant violated: a core literal is outside the column plan"
        size = len(rows)
        live, units = receipt[:size], receipt[size:2 * size]
        keys = [lid for lid, use in zip(layers, receipt[2 * size:], strict=True) if use]
        metrics = session.metrics
        metrics.wave_block_rows_lifted += size
        metrics.wave_block_discharged += size - sum(live)
        metrics.wave_block_unit_writes += sum(units)
        if not any(units):
            return rows if all(live) else rows.select(torch.where(alive)[0])
        restricted = closed[writes > 0, :slab.plan.col_literal.numel()]
        session.note_block_restricted(restricted.to(torch.long) * slab.plan.col_literal)
        keep = torch.where(alive)[0]
        phase_keys = {lid: value.shape[1] for lid, value in (rows.split_signs or {}).items()}
        specs = _state_spec_row_count(rows)
        for lid in keys:
            phase_keys.setdefault(lid, specs)
        lifted = slab.materialize(rows.select(keep), PackedPhases(closed[keep], phase_keys))
        lifted.propagation_revision = torch.full_like(keep, lift.core.revision)
        return lifted
