# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Frontier writes, proof-coverage accounting and memory recovery for one BaB wave."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, cast

import torch

from act.back_end.bab.branching.bounding import BoundingStrategy, TopKBounding
from act.back_end.bab.climb import ClimbSession
from act.back_end.bab.frontier import PackedPhases, TensorFrontier
from act.back_end.bab.frontier_memory import BudgetOutOfMemory, FrontierMemoryPlanner
from act.back_end.bab.frontier_pool import SlabCheckpoint, SlabTopKBounding
from act.back_end.bab.frontier_wave import WaveBlocks
from act.back_end.bab.node import SubproblemBatch
from act.config.config import BaBConfig

if TYPE_CHECKING:
    from act.pipeline.gui.bab_gui import BaBProgressEmitter


@dataclass
class Retirements:
    """Any retired lane vetoes an empty-frontier proof, unless the wave is rolled back."""

    dropped_max_depth_nodes: int = 0
    unsplittable_inputs: int = 0
    any_retired_no_relu_candidate: bool = False
    any_retired_terminal: bool = False

    @property
    def any_dropped_max_depth(self) -> bool:
        return self.dropped_max_depth_nodes > 0


@dataclass
class SplitChildren:
    parents: SubproblemBatch
    children: SubproblemBatch
    parent_index: torch.Tensor
    phases: PackedPhases | None = None


@dataclass
class SearchFrontier:
    """Counters and queue ownership shared by all attempts at one property."""

    pool: BoundingStrategy
    planner: FrontierMemoryPlanner
    slab_pool: SlabTopKBounding | None
    wave_blocks: WaveBlocks | None
    climb: ClimbSession | None
    progress_emitter: BaBProgressEmitter | None
    provenance: bool
    frontier_cap: int
    batch_policy: BaBConfig
    effective_batch: int
    processed: int
    node_counter: int
    terminal_stats: dict[str, Any]
    iteration: int = 0
    max_k_seen: int = 0
    dropped_frontier_cap_nodes: int = 0
    pending_oom_nodes: int = 0
    any_oom_exhausted: bool = False
    retired: Retirements = field(default_factory=Retirements)

    @property
    def any_dropped_frontier_cap(self) -> bool:
        return self.dropped_frontier_cap_nodes > 0

    @property
    def remaining(self) -> int:
        held = self.wave_blocks.held_rows if self.wave_blocks is not None else 0
        return len(self.pool) + self.pending_oom_nodes + held

    def enforce_cap(self, *, report_eviction: bool = True) -> None:
        """Eviction loses coverage and must veto a final certificate."""
        pool, frontier_cap = self.pool, self.frontier_cap
        progress_emitter = self.progress_emitter if report_eviction else None
        if frontier_cap > 0 and len(pool) > frontier_cap:
            before_ids = pool.node_ids() if progress_emitter is not None else []
            dropped = pool.evict_to(frontier_cap)
            if progress_emitter is not None:
                progress_emitter.record_eviction(before_ids, pool.node_ids())
            self.dropped_frontier_cap_nodes += dropped


class WaveTransaction:
    """Keep the popped cover intact until every child from this wave can be pushed.

    When memory planning is active the LP fallback and ordinary splits must commit
    together. Otherwise a retry could duplicate children or lose an unresolved lane.
    """

    def __init__(self, run: SearchFrontier, remaining_nodes: int, trace_before: int):
        self.run = run
        self.original_batch: SubproblemBatch | None = None
        self.in_prepop_climb = False
        self.wave_committed = False
        self.wave_accounted = False
        self.k_actual = 0
        self.pool_before = len(run.pool)
        self.k_requested = min(self.pool_before, run.effective_batch, remaining_nodes)
        self.batch_max_depth = 0
        self.iteration_before = run.iteration
        self.trace_before = trace_before
        self.pass_start: dict[str, int] = {}
        self.copy_start = 0
        self.pending_children: list[SubproblemBatch] = []
        self.pending_phases: PackedPhases | None = None
        self.pending_phase_owner: TensorFrontier | None = None
        self.counter_before = run.node_counter
        self.retirement_before = replace(run.retired)
        planner, terminal_stats = run.planner, run.terminal_stats
        self.terminal_before: dict[str, Any] = dict(terminal_stats) if planner.active else {}
        if planner.active and terminal_stats:
            self.terminal_before["terminal_failure_reasons"] = dict(terminal_stats["terminal_failure_reasons"])
        self.frontier_checkpoint: SubproblemBatch | SlabCheckpoint | None = None
        self.climb_checkpoint: tuple[bool, tuple[int, ...]] | None = None
        self.checkpoint_tensors: tuple[torch.Tensor, ...] = ()
        self.memory_checkpoint: tuple[bool, int] = planner.offloaded, planner.evicted_nodes

    def restrict(self, unresolved: SubproblemBatch) -> tuple[SubproblemBatch, torch.Tensor]:
        """Take a checkpoint before CLIMB can change the surviving frontier rows."""
        run = self.run
        climb, pool, planner, slab_pool = run.climb, run.pool, run.planner, run.slab_pool
        assert climb is not None
        if planner.active:
            self.memory_checkpoint = planner.offloaded, planner.evicted_nodes
            self.frontier_checkpoint = (
                slab_pool.begin_transaction() if slab_pool is not None
                else cast(TopKBounding, pool).checkpoint()
            )
            self.climb_checkpoint = climb.checkpoint_frontier()
            self.checkpoint_tensors = (
                tuple(self.frontier_checkpoint.tensors()) if self.frontier_checkpoint is not None else ()
            )
        unresolved, kept_rows = climb.before_split(cast(TopKBounding, pool), unresolved)
        if isinstance(self.frontier_checkpoint, SlabCheckpoint):
            self.checkpoint_tensors = tuple(self.frontier_checkpoint.tensors())
        return unresolved, kept_rows

    def enqueue(self, split: SplitChildren) -> None:
        """Assign provenance once, then stage or directly publish the split."""
        run = self.run
        parents, children, parent_index, phases = (
            split.parents, split.children, split.parent_index, split.phases,
        )
        progress_emitter, provenance = run.progress_emitter, run.provenance
        planner, pool, slab_pool, climb = run.planner, run.pool, run.slab_pool, run.climb
        if provenance:
            assert parents.node_id is not None
            children.parent_id = parents.node_id.index_select(
                0, parent_index.to(parents.node_id.device),
            )
            nc = children.batch_size
            children.node_id = torch.arange(
                run.node_counter, run.node_counter + nc, device=children.lb.device, dtype=torch.long,
            )
            run.node_counter += nc
        if progress_emitter is not None:
            assert phases is None
            progress_emitter.record_children(parents, children, parent_index)
        # Commit terminal fallback and ordinary children together. A later
        # allocation failure must never requeue parents of already-pushed rows.
        if planner.active:
            self.pending_children.append(children)
            if phases is not None:
                assert slab_pool is not None and slab_pool.slab is not None
                self.pending_phases, self.pending_phase_owner = phases, slab_pool.slab
        else:
            if phases is None:
                pool.push(children)
            else:
                assert slab_pool is not None
                slab_pool.push(children, phases)
            if climb is not None:
                climb.after_children(children.batch_size, len(pool))
            run.enforce_cap()

    def commit(self, batch: SubproblemBatch) -> None:
        """Publish staged children and record the point beyond which retry is unsafe."""
        run = self.run
        planner, pool, slab_pool, climb = run.planner, run.pool, run.slab_pool, run.climb
        if self.pending_children:
            if self.pending_phases is not None and len(self.pending_children) > 1:
                assert self.pending_phase_owner is not None
                self.pending_children[-1] = self.pending_phase_owner.materialize(
                    self.pending_children[-1], self.pending_phases,
                )
                self.pending_phases = None
            incoming = self.pending_children[0]
            for extra_children in self.pending_children[1:]:
                # Both sources and the concat destination coexist at peak.
                sources = tuple(incoming.tensors()) + tuple(extra_children.tensors())
                temporary = sum(t.numel() * t.element_size() for t in sources)
                if not planner.snapshot(
                    pool, incoming, (*batch.tensors(), *extra_children.tensors(), *self.checkpoint_tensors),
                    temporary,
                ).fits:
                    raise BudgetOutOfMemory("staged children concatenation budget")
                incoming = incoming.concat(extra_children)
            incoming = planner.prepare_push(
                pool, incoming, (*batch.tensors(), *self.checkpoint_tensors),
                allow_evict=run.effective_batch == 1,
            )
            if self.pending_phases is not None:
                assert slab_pool is not None and self.pending_phase_owner is not None
                if slab_pool.slab is None:
                    dense = self.pending_phase_owner.materialize(incoming, self.pending_phases)
                    pool.push(dense.to(incoming.lb.device))
                else:
                    slab_pool.push(incoming, self.pending_phases)
            else:
                pool.push(incoming)
            self.wave_committed = True
            if climb is not None:
                climb.after_children(incoming.batch_size, len(pool))
            self.pending_children.clear()
            self.pending_phases = self.pending_phase_owner = None
        run.enforce_cap()
        run.processed += self.k_actual
        self.wave_accounted = True
        self.wave_committed = True

    def release(self) -> None:
        """Release checkpoint storage before the next wave is sized."""
        self.original_batch = None
        self.frontier_checkpoint = self.climb_checkpoint = None
        self.checkpoint_tensors = ()
        if self.run.slab_pool is not None:
            self.run.slab_pool.commit_transaction()

    def recover(self, report: Callable[[], None]) -> bool:
        """Restore unfinished domains only after the failed solve's traceback is gone."""
        run = self.run
        planner, pool, climb = run.planner, run.pool, run.climb
        wave_blocks, batch_policy = run.wave_blocks, run.batch_policy
        terminal_stats, original_batch = run.terminal_stats, self.original_batch
        self.pending_children.clear()
        self.pending_phases = self.pending_phase_owner = None
        restored = original_batch is None
        prepop_relieved = False
        if not self.wave_committed and planner.active:
            if self.climb_checkpoint is not None:
                assert climb is not None
                cast(TopKBounding, pool).restore(self.frontier_checkpoint)
                climb.restore_frontier(self.climb_checkpoint)
                planner.offloaded, planner.evicted_nodes = self.memory_checkpoint
                self.frontier_checkpoint = self.climb_checkpoint = None
                self.checkpoint_tensors = ()
            # Completed complement probes retain their consumed node budget
            # and valid learned cores even when the main wave retries.
            run.node_counter = self.counter_before
            run.retired = self.retirement_before
            terminal_calls = {
                key: terminal_stats[key]
                for key in ("terminal_lp_calls", "terminal_lp_lanes")
                if key in terminal_stats
            }
            terminal_stats.clear()
            terminal_stats.update(self.terminal_before)
            terminal_stats.update(terminal_calls)
            try:
                if original_batch is None:
                    if wave_blocks is not None:
                        # A held block's Lift refers to cores and a slab the relief may replace.
                        wave_blocks.drop_lifts()
                    before_relief = planner.offload_count, planner.warm_drop_count
                    planner._relieve(pool)
                    prepop_relieved = before_relief != (
                        planner.offload_count, planner.warm_drop_count,
                    )
                else:
                    original_batch = self.original_batch = original_batch.drop_warm_state()
                    planner._relieve(pool)
                    if planner.offloaded:
                        original_batch = self.original_batch = original_batch.to("cpu")
                    pool.push(original_batch)
                    for block in wave_blocks.drain() if wave_blocks is not None else ():
                        held = block.drop_warm_state()
                        pool.push(held.to("cpu") if planner.offloaded else held)
                    restored = True
            except torch.cuda.OutOfMemoryError:
                # Retain the domain count even if requeue itself cannot
                # allocate. This is an UNKNOWN, never an empty-pool proof.
                if original_batch is not None:
                    run.pending_oom_nodes = original_batch.batch_size
        if self.wave_committed and not self.wave_accounted:
            run.processed += self.k_actual
        report()
        failed_k = self.k_actual or self.k_requested or run.effective_batch
        if self.in_prepop_climb and prepop_relieved:
            # Pre-pop CLIMB work gathers the full frontier, independently of K.
            # Retry only after offload or warm-state removal actually helped.
            planner.oom_retries += 1
            return True
        if not (planner.active and restored and not self.wave_committed
                and not self.in_prepop_climb and failed_k > 1):
            if original_batch is not None and not restored and not self.wave_committed:
                run.pending_oom_nodes = original_batch.batch_size
            planner.oom_failures += 1
            run.any_oom_exhausted = True
            return False
        run.effective_batch = max(1, min(run.effective_batch // 2, failed_k // 2))
        if not planner.wave_oom_budget:
            # An allocation failed: keep recalibration from returning to that size.
            # A planner budget check is re-evaluated every wave, so it only halves this one.
            batch_policy.auto_batch_cap = min(batch_policy.auto_batch_cap, run.effective_batch)
            batch_policy.auto_batch_floor = min(batch_policy.auto_batch_floor, run.effective_batch)
        planner.oom_retries += 1
        return True
