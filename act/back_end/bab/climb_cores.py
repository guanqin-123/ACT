# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Signed ReLU phase literals and a query-local library of certified cores.

The session checks proof scope and restores folded conditions before insertion.
This module only manipulates literal sets and decision order. It has no access
to the search frontier, solver, or a shared cache across verification queries.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import torch

from act.back_end.bab.node import _encode_literal_tensor, _relu_literal_layout
from act.back_end.core import Net
from act.util.device_manager import get_default_device


class CoreSource(Enum):
    """The certificate behind a learned core."""

    RELATION = "relation"
    """A certified strict root gap excludes the phase pair {z_j+, z_i-}."""
    FORWARD = "forward"
    """A forward-only certificate of a row: no multiplier prices a deletion, so the row keeps
    all its conditions."""
    DUAL = "dual"
    """A dual certificate of a row, with the conditions it does not use dropped by the mask
    (zero eta and nu) or by a checked replay."""
    TERMINAL_LP = "terminal_lp"
    """A checked LP certificate of a candidate-less row, reduced only under a fresh certificate."""


@dataclass(frozen=True)
class CoreProof:
    """Cores learned together, with the certificate behind them and where they hold.

    Each row contains signed phases on the query's root input box. The session
    rejects input-split proofs and adds any folded phases before storage. A stored
    core applies only where all its literals hold for the same property.
    """

    rows: torch.Tensor
    source: CoreSource
    suppress_complements: bool = False


@dataclass(frozen=True)
class LiteralCodec:
    """Immutable DIMACS-style codec for the network's ReLU phase literals."""

    layer_ids: Tuple[int, ...]
    widths: Tuple[int, ...]
    offsets: Tuple[int, ...]

    @classmethod
    def from_net(cls, net: Net) -> LiteralCodec:
        return cls(*_relu_literal_layout(net))

    def __post_init__(self) -> None:
        if len(self.layer_ids) != len(self.widths) or len(self.widths) != len(self.offsets):
            raise ValueError("literal codec tables must have equal lengths")
        if tuple(sorted(self.layer_ids)) != self.layer_ids:
            raise ValueError("literal codec layer ids must be increasing")
        expected = 0
        for width, offset in zip(self.widths, self.offsets):
            if width < 0 or offset != expected:
                raise ValueError("literal codec offsets must be contiguous")
            expected += width

    def _layer_index(self, layer_id: int) -> int:
        index = bisect.bisect_left(self.layer_ids, layer_id)
        if index == len(self.layer_ids) or self.layer_ids[index] != layer_id:
            raise KeyError(layer_id)
        return index

    def width(self, layer_id: int) -> int:
        return self.widths[self._layer_index(layer_id)]

    def encode(self, layer_id: int, neuron: int, sign: int) -> int:
        index = self._layer_index(layer_id)
        if neuron < 0 or neuron >= self.widths[index]:
            raise IndexError(neuron)
        if sign not in (-1, 1):
            raise ValueError("literal sign must be -1 or 1")
        return sign * (self.offsets[index] + neuron + 1)

    def decode(self, lit: int) -> tuple[int, int, int]:
        if lit == 0:
            raise ValueError("zero is literal padding")
        variable = abs(lit) - 1
        index = bisect.bisect_right(self.offsets, variable) - 1
        if index < 0 or variable >= self.offsets[index] + self.widths[index]:
            raise IndexError(variable)
        return self.layer_ids[index], variable - self.offsets[index], 1 if lit > 0 else -1

    def encode_tensor(
        self, layer_ids: torch.Tensor, neurons: torch.Tensor, signs: torch.Tensor
    ) -> torch.Tensor:
        return _encode_literal_tensor(self.layer_ids, self.offsets, layer_ids, neurons, signs)

    def decode_tensor(
        self, literals: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        variables = literals.abs() - 1
        ends = torch.tensor(
            tuple(offset + width for offset, width in zip(self.offsets, self.widths)),
            dtype=torch.long,
            device=literals.device,
        )
        offsets = torch.tensor(self.offsets, dtype=torch.long, device=literals.device)
        layer_ids = torch.tensor(self.layer_ids, dtype=torch.long, device=literals.device)
        indices = torch.searchsorted(ends, variables.clamp(min=0), right=True)
        flat_indices = indices.reshape(-1)
        return (
            layer_ids.index_select(0, flat_indices).reshape_as(literals),
            variables - offsets.index_select(0, flat_indices).reshape_as(literals),
            literals.sign(),
        )


def _canonical_rows(rows: torch.Tensor) -> torch.Tensor:
    """Sort exact signed literals by variable, with unique values and zero padding."""
    keys = rows.abs().masked_fill(rows == 0, torch.iinfo(torch.long).max)
    rows = rows.gather(1, keys.argsort(dim=1, stable=True))
    if rows.shape[1] > 1:
        repeated = (rows[:, 1:].abs() == rows[:, :-1].abs()) & (rows[:, 1:] != 0)
        if bool((repeated & (rows[:, 1:] != rows[:, :-1])).any()):
            raise ValueError("core contains complementary literals")
        rows[:, 1:] = rows[:, 1:].masked_fill(repeated, 0)
        rows = rows.gather(1, rows.abs().masked_fill(rows == 0, torch.iinfo(torch.long).max).argsort(dim=1, stable=True))
    width = int((rows != 0).sum(1).max()) if rows.shape[0] else 0
    return rows[:, :width]


def _subset_rows(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Exact pairwise subset test; callers bound both row dimensions."""
    if right.shape[1] == 0:
        return (left == 0).all(1)[:, None].expand(-1, right.shape[0])
    keys = right.abs().masked_fill(right == 0, torch.iinfo(torch.long).max)
    indices = torch.searchsorted(
        keys[None].expand(left.shape[0], -1, -1).contiguous(),
        left.abs()[:, None].expand(-1, right.shape[0], -1).contiguous(),
    ).clamp(max=right.shape[1] - 1)
    matched = right[None].expand(left.shape[0], -1, -1).gather(2, indices)
    return ((left[:, None] == 0) | (left[:, None] == matched)).all(2)


def _first_unique_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Distinct rows with the position of each row's first occurrence."""
    if rows.shape[1] == 0:  # Only the empty core, however many pairs derived it.
        return rows[:1], torch.zeros(1, dtype=torch.long, device=rows.device)
    unique, inverse = torch.unique(rows, dim=0, return_inverse=True)
    first = torch.full((unique.shape[0],), rows.shape[0], dtype=torch.long, device=rows.device)
    first.scatter_reduce_(0, inverse, torch.arange(rows.shape[0], device=rows.device), "amin")
    return unique, first


def _canonical_ranked(
    rows: torch.Tensor, ranks: Optional[torch.Tensor],
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Carry decision chronology as metadata beside canonical literal storage."""
    canonical = _canonical_rows(rows)
    if ranks is None:
        return canonical, None
    ranked = torch.zeros_like(canonical)
    if canonical.shape[1]:
        keys = canonical.abs().masked_fill(canonical == 0, torch.iinfo(torch.long).max)
        positions = torch.searchsorted(keys.contiguous(), rows.abs().contiguous()).clamp(max=canonical.shape[1] - 1)
        ranked.scatter_reduce_(1, positions, ranks.masked_fill(rows == 0, 0), reduce="amax")
    return canonical, ranked


def _counters_non_decreasing(
    before: tuple[int, int, int], after: tuple[int, int, int]
) -> bool:
    return all(current >= previous for previous, current in zip(before, after))


def pack_split_matrix(
    split_signs: Optional[Dict[int, torch.Tensor]],
    n_rows: int,
    codec: LiteralCodec,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Pack split-state dictionaries into zero-padded signed literal rows."""
    target_device = (
        next(iter(split_signs.values())).device
        if split_signs
        else (device if device is not None else get_default_device())
    )
    if n_rows == 0:
        return torch.empty((0, 0), dtype=torch.long, device=target_device)
    row_parts: List[torch.Tensor] = []
    literal_parts: List[torch.Tensor] = []
    count_parts: List[torch.Tensor] = []
    if split_signs:
        for layer_id in sorted(split_signs):
            values = split_signs[layer_id]
            if values.shape[0] != n_rows:
                raise ValueError("split_signs leading dimension mismatch")
            flattened = values.reshape(n_rows, values.shape[1], -1)
            first = flattened[:, :1, :]
            if not torch.equal(flattened, first.expand_as(flattened)):
                raise ValueError("CLIMB requires spec-invariant split signs")
            width = flattened.shape[-1]
            if codec.width(layer_id) != width:
                raise ValueError("split_signs width does not match literal codec")
            lane_values = first[:, 0, :].to(target_device)
            positions = torch.nonzero(lane_values, as_tuple=False)
            counts = torch.bincount(positions[:, 0], minlength=n_rows)
            count_parts.append(counts)
            row_parts.append(positions[:, 0])
            literal_parts.append(
                codec.encode_tensor(
                    torch.full_like(positions[:, 0], layer_id),
                    positions[:, 1],
                    lane_values[positions[:, 0], positions[:, 1]].sign(),
                )
            )
    if not count_parts:
        return torch.zeros((n_rows, 0), dtype=torch.long, device=target_device)
    total_counts = torch.stack(count_parts).sum(dim=0)
    packed = torch.zeros(
        (n_rows, int(total_counts.max())), dtype=torch.long, device=target_device
    )
    layer_bases = torch.zeros(n_rows, dtype=torch.long, device=target_device)
    for rows, literals, counts in zip(row_parts, literal_parts, count_parts):
        starts = counts.cumsum(0) - counts
        local_slots = torch.arange(rows.numel(), device=target_device) - torch.repeat_interleave(
            starts, counts
        )
        packed[rows, layer_bases[rows] + local_slots] = literals
        layer_bases += counts
    return packed


class CoreLibrary:
    """One packed tensor of certified cores. Comparisons use bounded tiles."""

    def __init__(self, max_cores: int, *, track_complements: bool = False) -> None:
        if max_cores < 1:
            raise ValueError("max_cores must be positive")
        self.max_cores = max_cores
        self.subsumed = 0
        self.resolved = 0
        self.evicted = 0
        self.covering_resolved = 0
        # Bumped whenever the stored antichain changes, so a row is only rescanned
        # when a core could differ from the set it reached a fixed point against.
        self.revision = 0
        self._cores = torch.empty((0, 0), dtype=torch.long)
        self._ranks = torch.empty((0, 0), dtype=torch.long) if track_complements else None
        self._attempted = torch.empty(0, dtype=torch.bool)
        self.chunk = 128

    @property
    def core_count(self) -> int:
        return self._cores.shape[0]

    def _admit_new(
        self, rows: torch.Tensor, ranks: Optional[torch.Tensor], *, attempted: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Store rows no stored core subsumes, dropping supersets.

        Return the mask of stored rows kept and an all-true mask of the rows added.
        """
        width = max(self._cores.shape[1], rows.shape[1])
        stored = torch.nn.functional.pad(self._cores, (0, width - self._cores.shape[1]))
        rows = torch.nn.functional.pad(rows, (0, width - rows.shape[1]))
        keep_new = torch.ones(rows.shape[0], dtype=torch.bool, device=rows.device)
        keep_old = torch.ones(stored.shape[0], dtype=torch.bool, device=rows.device)
        lengths = rows.ne(0).sum(1)
        for start in range(0, rows.shape[0], self.chunk):
            tile = rows[start:start + self.chunk]
            for other in range(0, stored.shape[0], self.chunk):
                keep_old[other:other + self.chunk] &= ~_subset_rows(tile, stored[other:other + self.chunk]).any(0)
            for other in range(0, rows.shape[0], self.chunk):
                # Rows are distinct, so a subset among them is strictly shorter.
                keep_new[start:start + self.chunk] &= ~(
                    _subset_rows(rows[other:other + self.chunk], tile)
                    & (lengths[other:other + self.chunk, None] < lengths[None, start:start + self.chunk])
                ).any(0)
        self._cores = torch.cat((stored[keep_old], rows[keep_new]))
        if self._ranks is not None:
            assert ranks is not None
            self._ranks = torch.cat((
                torch.nn.functional.pad(self._ranks, (0, width - self._ranks.shape[1]))[keep_old],
                torch.nn.functional.pad(ranks, (0, width - ranks.shape[1]))[keep_new],
            ))
            self._attempted = torch.cat((
                self._attempted[keep_old],
                torch.full((int(keep_new.sum()),), attempted, dtype=torch.bool, device=rows.device),
            ))
        return keep_old, torch.ones(int(keep_new.sum()), dtype=torch.bool, device=rows.device)

    def insert(self, packed: torch.Tensor, *, suppress_complements: bool = False) -> int:
        """Admit a whole batch, preserving chronological insertion counters."""
        if packed.shape[0] == 0:
            return 0
        counters_before = (self.subsumed, self.resolved, self.evicted)
        cores_before = self._cores
        ranks = (torch.arange(1, packed.shape[1] + 1, device=packed.device)[None].expand_as(packed)
                 if self._ranks is not None else None)
        packed, ranks = _canonical_ranked(packed, ranks)
        old_count = self.core_count
        width = max(self._cores.shape[1], packed.shape[1])
        rows = torch.cat((
            torch.nn.functional.pad(self._cores.to(packed.device), (0, width - self._cores.shape[1])),
            torch.nn.functional.pad(packed, (0, width - packed.shape[1])),
        ))
        count = rows.shape[0]
        ids = torch.arange(count, device=packed.device)
        lengths = rows.ne(0).sum(1)
        keep = torch.ones(count, dtype=torch.bool, device=packed.device)
        admitted = torch.ones_like(keep)
        chunk = min(self.chunk, max(1, int((1048576 / max(1, width)) ** .5)))
        for start in range(0, count, chunk):
            stop = min(start + chunk, count)
            for other in range(0, count, chunk):
                end = min(other + chunk, count)
                if stop <= old_count and end <= old_count:
                    continue  # The existing library is already an antichain.
                subset = _subset_rows(rows[other:end], rows[start:stop])
                earlier = ids[other:end, None] < ids[None, start:stop]
                shorter = lengths[other:end, None] < lengths[None, start:stop]
                admitted[start:stop] &= ~(subset & earlier).any(0)
                keep[start:stop] &= ~(subset & (shorter | earlier)).any(0)
        inserted = int(admitted[old_count:].sum())
        # Every skipped incoming row or removed stored row increments the same
        # subsumption counter as sequential admission, including supersets that
        # were admitted earlier in this batch and removed by a later row.
        self.subsumed += count - int(keep.sum())
        self._cores = rows[keep]
        if self._ranks is not None:
            assert ranks is not None
            self._ranks = torch.cat((
                torch.nn.functional.pad(self._ranks.to(packed.device), (0, width - self._ranks.shape[1])),
                torch.nn.functional.pad(ranks, (0, width - ranks.shape[1])),
            ))[keep]
            self._attempted = torch.cat((
                self._attempted.to(packed.device),
                torch.full((packed.shape[0],), suppress_complements, dtype=torch.bool, device=packed.device),
            ))[keep]

        # Only pairs touching a new core can resolve: the rest were already
        # resolved, or could not be, against each other.
        pending = torch.zeros(self.core_count, dtype=torch.bool, device=packed.device)
        pending[int(keep[:old_count].sum()):] = True
        while (resolvents := self._find_resolvents(pending)) is not None:
            rows, row_ranks, owners, covering = resolvents
            revisit = torch.zeros_like(pending)
            revisit[owners] = True
            kept, fresh = self._admit_new(rows, row_ranks, attempted=suppress_complements)
            pending = torch.cat((revisit[kept], fresh))
            self.resolved += fresh.numel()
            self.covering_resolved += covering

        order = (self._cores != 0).sum(1).argsort(stable=True)
        self.evicted += max(0, self.core_count - self.max_cores)
        self._cores = _canonical_rows(self._cores[order[:self.max_cores]])
        if self._ranks is not None:
            self._ranks = self._ranks[order[:self.max_cores], :self._cores.shape[1]]
            self._attempted = self._attempted[order[:self.max_cores]]
        counters_after = (self.subsumed, self.resolved, self.evicted)
        assert _counters_non_decreasing(counters_before, counters_after), (
            "CLIMB invariant violated: core-library counters decreased "
            f"(before={counters_before}, after={counters_after})"
        )
        if not torch.equal(cores_before.to(self._cores.device), self._cores):
            self.revision += 1
        return inserted

    def _find_resolvents(
        self, pending: torch.Tensor,
    ) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, int]]:
        """One covering resolvent per pending core against the library, if any.

        ``C1 | {l}`` and ``C2 | {-l}`` with ``C1 <= C2`` cover both phases of
        ``C2``, so ``C2`` is a core, subsuming the longer side. Equal sides
        are the plain case. Over signed variables, ``(overlap + dot) / 2`` counts
        shared literals and ``(overlap - dot) / 2`` opposite ones, so one short
        literal is missing exactly when both counts single it out.

        Taking all resolvents of a core at once explodes: most are subsumed by the
        next round's. Each core therefore yields its first unsubsumed one per round
        and is revisited only if it survives. Returns the resolvents, their ranks,
        the pending rows that produced one, and how many were covering; None at the
        fixed point.
        """
        rows = self._cores
        new_rows = torch.where(pending)[0]
        if not new_rows.numel() or not rows.numel():
            return None
        values = rows[rows != 0]
        variables, columns = torch.unique(values.abs() - 1, sorted=True, return_inverse=True)
        dense = torch.zeros((rows.shape[0], variables.numel()), dtype=torch.float32, device=rows.device)
        lanes, slots = torch.nonzero(rows, as_tuple=True)
        dense[lanes, columns] = rows[lanes, slots].sign().to(dense)
        lengths = dense.abs().sum(1)
        found: List[torch.Tensor] = []
        for start in range(0, new_rows.numel(), self.chunk):
            selected = new_rows[start:start + self.chunk]
            for other in range(0, rows.shape[0], self.chunk):
                indices = torch.arange(other, min(other + self.chunk, rows.shape[0]), device=rows.device)
                dot = dense[selected] @ dense[indices].T
                overlap = dense[selected].abs() @ dense[indices].abs().T
                opposite = (overlap - dot) == 2
                shared = (overlap + dot) / 2
                # Either side may be the short one; the long side loses the pivot.
                as_short = torch.nonzero(opposite & (lengths[selected, None] - shared == 1))
                as_long = torch.nonzero(opposite & (lengths[indices][None] - shared == 1))
                # Columns: owner, partner, short row, long row.
                if as_short.numel():
                    owner, partner = selected[as_short[:, 0]], indices[as_short[:, 1]]
                    found.append(torch.stack((owner, partner, owner, partner), 1))
                if as_long.numel():
                    owner, partner = selected[as_long[:, 0]], indices[as_long[:, 1]]
                    found.append(torch.stack((owner, partner, partner, owner), 1))
        if not found:
            return None
        pairs = torch.cat(found)
        shorts, longs = pairs[:, 2], pairs[:, 3]
        pivots = (dense[shorts] * dense[longs] < 0).to(torch.int64).argmax(1)
        mask = rows[longs].abs() == (variables[pivots] + 1)[:, None]
        resolved, ranks = _canonical_ranked(
            rows[longs].masked_fill(mask, 0),
            self._ranks[longs].masked_fill(mask, 0) if self._ranks is not None else None,
        )
        width = max(rows.shape[1], resolved.shape[1])
        padded = torch.nn.functional.pad(resolved, (0, width - resolved.shape[1]))
        stored = torch.nn.functional.pad(rows, (0, width - rows.shape[1]))
        unsubsumed = torch.ones(resolved.shape[0], dtype=torch.bool, device=rows.device)
        for start in range(0, padded.shape[0], self.chunk):
            for other in range(0, stored.shape[0], self.chunk):
                unsubsumed[start:start + self.chunk] &= ~_subset_rows(
                    stored[other:other + self.chunk], padded[start:start + self.chunk],
                ).any(0)
        if not unsubsumed.any():
            return None
        # Library order decides each owner's first candidate, as a sequential scan would.
        candidates = torch.where(unsubsumed)[0]
        order = candidates[torch.argsort(pairs[candidates, 1], stable=True)]
        owners, inverse = torch.unique(pairs[order, 0], return_inverse=True)
        first = torch.full((owners.numel(),), order.numel(), dtype=torch.long, device=rows.device)
        first.scatter_reduce_(0, inverse, torch.arange(order.numel(), device=rows.device), "amin")
        chosen = order[first]
        unique, inverse_rows = _first_unique_rows(padded[chosen])
        covering = (lengths[shorts[chosen]] < lengths[longs[chosen]])[inverse_rows]
        kept_ranks = ranks[chosen][inverse_rows] if ranks is not None else None
        return unique, kept_ranks, owners, int(covering.sum())

    def take_complements(self, limit: int, device: torch.device) -> torch.Tensor:
        """Flip each new core's deepest actual decision once; never recurse."""
        if self._ranks is None:
            return torch.empty((0, 0), dtype=torch.long, device=device)
        rows = torch.where(~self._attempted & (self._cores != 0).any(1))[0][:max(0, limit)]
        self._attempted[rows] = True
        candidates = self._cores[rows].clone()
        if rows.numel():
            pivot = self._ranks[rows].argmax(1)
            candidates[torch.arange(rows.numel(), device=rows.device), pivot] *= -1
        return candidates.to(device)

    def pack(self, device: torch.device) -> torch.Tensor:
        return self._cores.to(device)
