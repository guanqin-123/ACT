# ===- act/back_end/bab/frontier_memory.py - Frontier Memory Policy ------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.
# ===---------------------------------------------------------------------====#
"""One CUDA budget for frontier storage, transfer, concatenation and waves."""

from __future__ import annotations

import os
import logging
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from traceback import clear_frames, extract_tb
from typing import TYPE_CHECKING, Iterable, Iterator

import torch

if TYPE_CHECKING:
    from act.back_end.bab.branching.bounding import BoundingStrategy
    from act.back_end.bab.frontier import TensorFrontier
    from act.back_end.bab.node import SubproblemBatch
    from act.config.config import BaBConfig

PER_CLASS_ALPHA_MAX_BYTES = 1024 * 1024**2
WARM_STATE_MAX_BYTES_PER_LANE = 32 * 1024**2


# Capacity installed by the single-instance runner, per CUDA device.
_ALLOCATOR_LIMITS: dict[int, int] = {}


def _allocator_limit(total: int, free: int, host: int | None, group: int | None,
                     shared: bool, requested_mib: int | None) -> int | None:
    """Leave capacity for host tensors and driver allocations on unified memory."""
    if requested_mib is not None:
        if requested_mib < 1:
            raise ValueError("cuda-memory-mib must be positive")
        return min(total, requested_mib * 2**20)
    if not shared:
        return None
    # A constraint on the host process alone need not catch CUDA allocations.
    # Keep half of the remaining shared capacity outside the CUDA allocator.
    usable = min(v for v in (total, free, host, group) if v is not None)
    return max(1, usable // 2)


def configure_cuda_allocator(requested_mib: int | None = None) -> int | None:
    """Use a catchable allocator OOM before GB10 exhausts host memory."""
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    shared = bool(getattr(props, "integrated", False)) or "GB10" in props.name
    free, total = torch.cuda.mem_get_info(device)
    limit = _allocator_limit(total, free, _meminfo_available(), _cgroup_headroom(),
                             shared, requested_mib)
    if limit is None:
        return None
    fraction = min(torch.cuda.get_per_process_memory_fraction(device),
                   limit / props.total_memory)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    _ALLOCATOR_LIMITS[device] = int(fraction * props.total_memory)
    return _ALLOCATOR_LIMITS[device]


def _cuda_budget_bytes(safety: float, device: torch.device | None = None) -> float:
    """Return the shared CUDA budget from total and process-reclaimable bytes."""
    if device is None:
        free, total = torch.cuda.mem_get_info()
        reclaimable = free + torch.cuda.memory_reserved()
    else:
        free, total = torch.cuda.mem_get_info(device)
        reclaimable = free + torch.cuda.memory_reserved(device)
    if _ALLOCATOR_LIMITS:
        index = torch.device(device).index if device is not None else None
        if index is None:
            index = torch.cuda.current_device()
        total = min(total, _ALLOCATOR_LIMITS.get(index, total))
    return min(float(total) * safety, float(reclaimable) * .9)


def auto_initial_batch(
    bound_elements: int, config: BaBConfig, budget_bytes: float | None = None,
) -> int:
    """Choose the conservative startup lane count before measured recalibration."""
    per_lane = 4.0 * max(1, bound_elements) * 256.0
    budget = _cuda_budget_bytes(float(config.auto_batch_safety)) if budget_bytes is None else budget_bytes
    return max(int(config.auto_batch_floor), min(int(config.auto_batch_cap), int(budget / per_lane)))


def auto_recalibrate_batch(
    peak_bytes: float, max_k_seen: int, config: BaBConfig,
    budget_bytes: float | None = None,
) -> int:
    """Choose the next lane count from the conservative measured bytes per lane."""
    bytes_per_lane = max(peak_bytes / max(1, max_k_seen), 1.0)
    budget = _cuda_budget_bytes(float(config.auto_batch_safety)) if budget_bytes is None else budget_bytes
    return max(
        int(config.auto_batch_floor),
        min(int(config.auto_batch_cap), int(budget / bytes_per_lane)),
    )


def allow_per_class_alpha(estimated_bytes: int) -> bool:
    """Keep per-row alpha storage within its memory budget."""
    return estimated_bytes <= PER_CLASS_ALPHA_MAX_BYTES


def allow_warm_state(estimated_bytes: int, lanes: int) -> bool:
    """Bound retained optimizer state without changing a domain or its proof."""
    return estimated_bytes <= max(1, lanes) * WARM_STATE_MAX_BYTES_PER_LANE


def _meminfo_available() -> int | None:
    """MemAvailable in bytes, or None where /proc/meminfo is missing or does not report it."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _cgroup_headroom() -> int | None:
    """Smallest ``memory.max - memory.current`` over this process's cgroup v2 and its ancestors.

    None when no level sets a limit or cgroup v2 is not mounted. Inside a container the
    walk starts at the container's cgroup root, which holds its limit.
    """
    try:
        with open("/proc/self/cgroup") as entries:
            path = next((line.strip()[3:] for line in entries if line.startswith("0::")), None)
    except OSError:
        return None
    if path is None:
        return None
    headroom: int | None = None
    level = os.path.join("/sys/fs/cgroup", os.path.normpath("/" + path.lstrip("/")).lstrip("/"))
    while True:
        try:
            with open(os.path.join(level, "memory.max")) as limit_file:
                limit = limit_file.read().strip()
            with open(os.path.join(level, "memory.current")) as usage_file:
                usage = int(usage_file.read())
            if limit != "max":
                left = max(0, int(limit) - usage)
                headroom = left if headroom is None else min(headroom, left)
        except (OSError, ValueError):
            pass
        if os.path.normpath(level) == "/sys/fs/cgroup":
            return headroom
        level = os.path.dirname(os.path.normpath(level))


class BudgetOutOfMemory(torch.cuda.OutOfMemoryError):
    """Raised by the planner's own budget checks: no allocation has failed."""


@dataclass(frozen=True)
class MemoryBudget:
    """A snapshot in bytes; outside allocations are never treated as free."""

    limit: int
    outside: int
    frontier: int
    incoming: int
    inflight: int
    temporary: int

    @property
    def available(self) -> int:
        """Additional wave bytes that fit after all already-held storage."""
        return max(0, self.limit - self.outside - self.frontier
                   - self.incoming - self.inflight - self.temporary)

    @property
    def fits(self) -> bool:
        """Whether held storage and the next temporary allocation fit."""
        return (self.outside + self.frontier + self.incoming
                + self.inflight + self.temporary <= self.limit)


class FrontierMemoryPlanner:
    """Manage storage pressure while the BaB loop owns its single effective K.

    CPU and safety=0 do not apply wave planning or move tensor payloads.
    Host offload retains complete domains; only a last-resort eviction loses
    coverage, and its count must veto an empty-frontier certificate.
    """

    def __init__(
        self, device: torch.device, safety: float, offload: bool,
        estimated_lane_bytes: int, lane_window: int = 0,
    ) -> None:
        self.device = device
        self.active = device.type == "cuda" and safety > 0
        self.safety = safety
        self.offload = offload
        self.lane_bytes = max(1, estimated_lane_bytes)
        self._observed_lane_bytes = 0
        # The root wave bounds every spec row; later waves carry only the
        # unproven rows, so an all-run maximum keeps the root's bytes per lane.
        self._recent_lane_bytes: deque[int] | None = (
            deque(maxlen=lane_window) if lane_window > 0 else None
        )
        self._pre_growth_wave_peak: int | None = None
        self.peak_allocated_bytes = 0
        self.peak_reserved_bytes = 0
        self.offloaded = False
        self.offload_count = 0
        self.warm_drop_count = 0
        self.evicted_nodes = 0
        self.oom_retries = 0
        self.oom_failures = 0
        self.wave_shrinks = 0
        self.alpha_waves = {"shared": 0, "per_row": 0}
        self.wave_oom = False
        self.wave_oom_budget = False

    def calibrate_initial_lane(self, pool: BoundingStrategy) -> None:
        """Do not mistake an unmeasured 256x working-set proxy for an allocation.

        With a hard allocator cap we can try one lane and measure it safely.
        Leave room for transfers, respecting at least two full bound tensors.
        Never override an observed cost or change an uncapped device.
        """
        if (not self.active or self._observed_lane_bytes or not _ALLOCATOR_LIMITS
                or self.device.type != "cuda"):
            return
        index = self.device.index
        if (index if index is not None else torch.cuda.current_device()) not in _ALLOCATOR_LIMITS:
            return
        free = self.snapshot(pool).available
        if free > 0 and self.lane_bytes > free:
            self.lane_bytes = max(1, self.lane_bytes // 128, free * 3 // 4)

    @contextmanager
    def wave(self) -> Iterator[None]:
        """End the failed traceback's lifetime before the caller restores domains."""
        self.wave_oom = False
        self.wave_oom_budget = False
        try:
            yield
        except torch.cuda.OutOfMemoryError as error:
            if error.__traceback__ is not None:
                if not isinstance(error, BudgetOutOfMemory) and not self.oom_retries:
                    trace = extract_tb(error.__traceback__, limit=-6)
                    where = " > ".join(f"{os.path.basename(frame.filename)}:{frame.lineno}"
                                       for frame in trace)
                    logging.getLogger(__name__).warning("CUDA allocation failed at %s (%s)",
                                                        where, str(error)[:150])
                clear_frames(error.__traceback__)
                error.__traceback__ = None
            self.wave_oom = True
            self.wave_oom_budget = isinstance(error, BudgetOutOfMemory)

    def metadata(self) -> dict[str, int | bool]:
        """Report independent loss and mitigation counters."""
        self._record_peak()
        return {
            "frontier_memory_active": self.active,
            "frontier_offload_count": self.offload_count,
            "frontier_warm_drop_count": self.warm_drop_count,
            "frontier_memory_evicted_nodes": self.evicted_nodes,
            "any_dropped_frontier_memory": self.evicted_nodes > 0,
            "oom_retries": self.oom_retries,
            "oom_failures": self.oom_failures,
            "memory_wave_shrinks": self.wave_shrinks,
            "shared_alpha_waves": self.alpha_waves["shared"],
            "per_row_alpha_waves": self.alpha_waves["per_row"],
            "peak_cuda_allocated_bytes": self.peak_allocated_bytes,
            "peak_cuda_reserved_bytes": self.peak_reserved_bytes,
        }

    def snapshot(
        self, pool: BoundingStrategy, incoming: SubproblemBatch | None = None,
        inflight: Iterable[torch.Tensor] = (), temporary: int = 0,
    ) -> MemoryBudget:
        """Count unique resident storage, including aliases across owners."""
        from act.back_end.bab.node import tensor_storage_bytes

        frontier = tuple(pool.resident_tensors())
        arriving = () if incoming is None else tuple(incoming.tensors())
        held = tuple(inflight)
        fbytes = tensor_storage_bytes(frontier, self.device)
        fibytes = tensor_storage_bytes(chain(frontier, arriving), self.device)
        owned = tensor_storage_bytes(chain(frontier, arriving, held), self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        limit = int(_cuda_budget_bytes(self.safety, self.device))
        return MemoryBudget(
            limit, max(0, allocated - owned), fbytes, fibytes - fbytes,
            owned - fibytes, temporary,
        )

    def _host_available(self) -> int:
        """Half of the host memory this process may still use; the other half is left for unrelated work.

        The kernel's MemAvailable (it counts reclaimable page cache; free pages alone can be a
        small fraction of it on a long-running host), capped by the headroom under the cgroup
        memory limits of the process; free pages where /proc/meminfo gives no MemAvailable.
        """
        available = _meminfo_available()
        if available is None:
            available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        headroom = _cgroup_headroom()
        if headroom is not None:
            available = min(available, headroom)
        return int(available) // 2

    def slab_capacity(self, row_bytes: int, search_limit: int) -> int:
        """Budget the full replacement while the current slab is still live."""
        if self.device.type != "cuda":
            budget = self._host_available()
        else:
            limit = int(_cuda_budget_bytes(self.safety if self.active else 1.0, self.device))
            budget = max(0, limit - torch.cuda.memory_allocated(self.device)) // 2
        return min(search_limit, budget // row_bytes)

    def grow_slab(self, slab: TensorFrontier, required: int, search_limit: int) -> int | None:
        """Return copied bytes, or decline a replacement that cannot fit."""
        target = min(search_limit, max(2 * slab.capacity, required))
        capacity = self.slab_capacity(slab.shape.row_bytes(slab.plan), target)
        if capacity < required:
            return None
        if self.active:
            self._pre_growth_wave_peak = torch.cuda.max_memory_allocated(self.device)
        return slab.grow(capacity)

    def _relieve(self, pool: BoundingStrategy) -> None:
        """Offload complete storage if affordable, otherwise discard warm state."""
        if (self.offload and not self.offloaded and len(pool)
                and sum(t.numel() * t.element_size() for t in pool.resident_tensors())
                <= self._host_available()):
            pool.to("cpu")
            self.offloaded = True
            self.offload_count += 1
        else:
            before = pool.storage_bytes()
            pool.drop_warm_state()
            self.warm_drop_count += int(pool.storage_bytes() < before)

    def pop_temporary(self, pool: BoundingStrategy, device: str | None = None) -> int:
        """Bound selected/remaining gathers while the original pool stays live.

        Both gather outputs together contain the full logical payload. A second
        payload covers padding/selection scratch; ranking uses linear indices.
        """
        target = torch.device(device) if device is not None else self.device
        from act.back_end.bab.frontier_pool import SlabTopKBounding

        if isinstance(pool, SlabTopKBounding) and pool.slab is not None:
            # Resident payload stays in its slots; wave adapters are per lane.
            return 64 * len(pool) if pool.slots.device.type == target.type else 0
        tensors = tuple(t for t in pool.resident_tensors() if t.device.type == target.type)
        if not tensors:
            return 0
        payload = sum(t.numel() * t.element_size() for t in tensors)
        return 2 * payload + 64 * len(pool)

    def plan_wave(self, pool: BoundingStrategy, requested: int) -> int:
        """Relieve storage, shrink K, then evict only if one lane cannot fit."""
        if not self.active:
            return requested

        def wave_bytes() -> int:
            # Mixed alpha groups can occupy only a subset of the lanes.
            # A frontier-wide average undercounts a pop selecting those lanes.
            return self.lane_bytes + sum(
                (t.numel() // t.shape[0]) * t.element_size()
                for t in pool.resident_tensors()
                if t.device.type != self.device.type and t.shape[0]
            )

        budget = self.snapshot(pool, temporary=self.pop_temporary(pool))
        if budget.available < requested * wave_bytes():
            self._relieve(pool)
            budget = self.snapshot(pool, temporary=self.pop_temporary(pool))
        chosen = min(requested, budget.available // wave_bytes())
        if self.offloaded and chosen < requested:
            before = pool.storage_bytes()
            pool.drop_warm_state()
            self.warm_drop_count += int(pool.storage_bytes() < before)
            budget = self.snapshot(pool, temporary=self.pop_temporary(pool))
            chosen = min(requested, budget.available // wave_bytes())
        # A host frontier consumes no device budget; evicting it cannot help.
        while chosen < 1 and len(pool) and budget.frontier:
            dropped = pool.evict_to(len(pool) // 2)
            self.evicted_nodes += dropped
            if not dropped:
                break
            budget = self.snapshot(pool, temporary=self.pop_temporary(pool))
            chosen = min(requested, budget.available // wave_bytes())
        if self.offloaded:
            # CPU pop is transactional too. Reducing K cannot remove its
            # remaining-frontier copy, so evict only after warm state is cold.
            if (pool.storage_bytes() + self.pop_temporary(pool, "cpu")
                    > self._host_available()):
                before = pool.storage_bytes()
                pool.drop_warm_state()
                self.warm_drop_count += int(pool.storage_bytes() < before)
                while len(pool) and (
                    pool.storage_bytes() + self.pop_temporary(pool, "cpu")
                    > self._host_available()
                ):
                    self.evicted_nodes += pool.evict_to(len(pool) // 2)
                budget = self.snapshot(pool, temporary=self.pop_temporary(pool))
                chosen = min(requested, budget.available // wave_bytes())
        if chosen < requested:
            self.wave_shrinks += 1
        return max(0, int(chosen))

    def prepare_push(
        self, pool: BoundingStrategy, incoming: SubproblemBatch,
        inflight: Iterable[torch.Tensor] = (),
        *, allow_evict: bool = False,
    ) -> SubproblemBatch:
        """Reserve the actual pool concat peak before committing incoming rows."""
        if not self.active:
            return incoming
        from act.back_end.bab.node import tensor_storage_bytes
        from act.back_end.solver.solver_dual import _alpha_tree_leaves

        held = tuple(inflight)
        warm_bytes = tensor_storage_bytes(chain(
            _alpha_tree_leaves(incoming.incremental_alpha),
            _alpha_tree_leaves(incoming.incremental_eta),
        ))
        if not allow_warm_state(warm_bytes, incoming.batch_size):
            incoming = incoming.drop_warm_state()
            self.warm_drop_count += 1
        from act.back_end.bab.frontier_pool import SlabTopKBounding

        if isinstance(pool, SlabTopKBounding):
            pool.reserve(incoming)
        extra = pool.projected_push_bytes(incoming)
        budget = self.snapshot(pool, incoming, held, extra)
        if not budget.fits:
            self._relieve(pool)
            incoming = incoming.drop_warm_state()
            self.warm_drop_count += 1
        if self.offloaded:
            # Transport and CPU concatenation coexist with the source payload.
            host_peak = pool.storage_bytes() + tensor_storage_bytes(incoming.tensors())
            host_peak += pool.projected_push_bytes(incoming)
            if host_peak > self._host_available():
                pool.drop_warm_state()
                incoming = incoming.drop_warm_state()
                self.warm_drop_count += 1
                if not allow_evict:
                    raise BudgetOutOfMemory("frontier host concatenation budget")
                while len(pool) and (
                    pool.storage_bytes() + tensor_storage_bytes(incoming.tensors())
                    + pool.projected_push_bytes(incoming) > self._host_available()
                ):
                    self.evicted_nodes += pool.evict_to(len(pool) // 2)
            if (pool.storage_bytes() + tensor_storage_bytes(incoming.tensors())
                    + pool.projected_push_bytes(incoming) > self._host_available()):
                raise BudgetOutOfMemory("frontier host transport budget")
            return incoming.to("cpu")
        while len(pool):
            budget = self.snapshot(
                pool, incoming, held, pool.projected_push_bytes(incoming),
            )
            if budget.fits:
                break
            if not allow_evict:
                raise BudgetOutOfMemory("frontier concatenation budget")
            self.evicted_nodes += pool.evict_to(len(pool) // 2)
        if not self.snapshot(
            pool, incoming, held, pool.projected_push_bytes(incoming),
        ).fits:
            raise BudgetOutOfMemory("incoming frontier exceeds memory budget")
        return incoming

    def begin_bound(self) -> int:
        """Measure extra wave allocation, excluding persistent/root storage."""
        if not self.active:
            return 0
        self._record_peak()
        self._pre_growth_wave_peak = None
        baseline = torch.cuda.memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        return baseline

    def end_bound(self, baseline: int, lanes: int) -> None:
        """Do not calibrate K from the transient overlap of two slabs."""
        if self.active:
            peak = self._pre_growth_wave_peak
            if peak is None:
                peak = torch.cuda.max_memory_allocated(self.device)
            self.observe_wave(peak - baseline, lanes)

    def observe_wave(self, peak_bytes: int, lanes: int) -> None:
        """Replace the startup estimate with observed incremental bytes per lane."""
        if self.active:
            self._record_peak()
            measured = (max(0, peak_bytes) + max(1, lanes) - 1) // max(1, lanes)
            if self._recent_lane_bytes is None:
                self._observed_lane_bytes = max(self._observed_lane_bytes, measured)
            else:
                self._recent_lane_bytes.append(measured)
                self._observed_lane_bytes = max(self._recent_lane_bytes)
            self.lane_bytes = max(1, self._observed_lane_bytes)

    def _record_peak(self) -> None:
        """Preserve run peaks in metadata before resetting per-wave counters."""
        if self.active:
            self.peak_allocated_bytes = max(
                self.peak_allocated_bytes, torch.cuda.max_memory_allocated(self.device),
            )
            self.peak_reserved_bytes = max(
                self.peak_reserved_bytes, torch.cuda.max_memory_reserved(self.device),
            )
