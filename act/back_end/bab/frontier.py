# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Query-local column layout and storage for the alternate CLIMB frontier."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch

from act.back_end.bab.climb import LiteralCodec
from act.back_end.bab.node import SubproblemBatch, _child_lanes, _state_spec_row_count
from act.back_end.core import Bounds
from act.back_end.solver.solver_dual import AlphaState, MixedAlpha


@dataclass(frozen=True, slots=True)
class LayerColumns:
    """A contiguous group of columns sharing an activation and breakpoint."""

    span: slice
    neurons: torch.Tensor
    neuron_to_col: torch.Tensor
    literal_offset: int


@dataclass(frozen=True, slots=True)
class ColumnPlan:
    """Fixed activation literals over the final root intervals.

    The current brancher supplies zero-breakpoint ReLU literals through the
    canonical codec. The slab and its adapters operate on column indices.
    """

    layers: Mapping[int, LayerColumns]
    col_layer: torch.Tensor
    col_neuron: torch.Tensor
    col_kind: torch.Tensor
    col_break: torch.Tensor
    col_literal: torch.Tensor
    padded_width: int
    plan_version: int = 0

    @classmethod
    def build(cls, codec: LiteralCodec, root: Mapping[int, Bounds]) -> ColumnPlan:
        """Number the unstable root neurons in canonical literal order."""
        lower = next(iter(root.values())).lb
        device = lower.device
        layers: dict[int, LayerColumns] = {}
        cursor = 0
        for lid, width, offset in zip(codec.layer_ids, codec.widths, codec.offsets, strict=True):
            bounds = root[lid]
            lb, ub = bounds.lb.reshape(-1), bounds.ub.reshape(-1)
            assert lb.numel() == width, "CLIMB invariant violated: root column width mismatch"
            neurons = torch.where((lb < 0) & (ub > 0))[0]
            end = cursor + neurons.numel()
            reverse = torch.full((width,), -1, dtype=torch.long, device=device)
            reverse[neurons] = torch.arange(cursor, end, device=device)
            layers[lid] = LayerColumns(slice(cursor, end), neurons, reverse, offset)
            cursor = end
        index = torch.empty(0, dtype=torch.long, device=device)
        return cls(
            layers=layers,
            col_layer=torch.cat([torch.full_like(layer.neurons, lid, dtype=torch.int32)
                                 for lid, layer in layers.items()]) if layers else index.to(torch.int32),
            col_neuron=torch.cat([layer.neurons for layer in layers.values()]) if layers else index,
            col_kind=torch.zeros(cursor, dtype=torch.int8, device=device),
            col_break=lower.new_zeros(cursor),
            col_literal=torch.cat([layer.neurons + layer.literal_offset + 1
                                   for layer in layers.values()]) if layers else index,
            padded_width=((cursor + 63) // 64) * 64,
        )


@dataclass(frozen=True, slots=True)
class FrontierShape:
    """Per-slot dimensions that remain fixed for the search."""

    decisions: int
    eta_rows: int
    alpha_rows: int
    provenance: bool

    def row_bytes(self, plan: ColumnPlan) -> int:
        scalar = plan.col_break.element_size()
        return (
            plan.padded_width * (1 + scalar * (self.alpha_rows + self.eta_rows))
            + self.decisions * 8 + 2 * scalar + 2 * 4 + 2 + 16 * self.provenance
            + 4 + 8
        )


@dataclass(frozen=True, slots=True)
class PackedPhases:
    """Child phases awaiting publication, with the legacy layer schema."""

    signs: torch.Tensor
    keys: Mapping[int, int]


class TensorFrontier:
    """Fixed-capacity row storage; the pool owns reachability and slot order."""

    def __init__(self, plan: ColumnPlan, root: SubproblemBatch, shape: FrontierShape, capacity: int) -> None:
        self.plan = plan
        self.shape = shape
        self.capacity = capacity
        self.lb, self.ub = root.lb[:1], root.ub[:1]
        device, width = root.lb.device, plan.padded_width
        self.S = torch.zeros((capacity, width), device=device, dtype=torch.int8)
        self.live = torch.zeros(capacity, device=device, dtype=torch.bool)
        self.free = torch.arange(capacity - 1, -1, -1, device=device, dtype=torch.int32)
        self.nfree = capacity
        self.alpha = root.lb.new_empty((capacity, shape.alpha_rows, width))
        self.eta = root.lb.new_empty((capacity, shape.eta_rows, width))
        self.lower_bound = root.lb.new_empty(capacity)
        self.parent_margins = root.lb.new_empty(capacity)
        self.depth = torch.empty(capacity, device=device, dtype=torch.int32)
        self.rev = torch.empty_like(self.depth)
        self.warm = torch.empty_like(self.live)
        self.decisions = torch.empty((capacity, shape.decisions), device=device, dtype=torch.long)
        self.node_id = torch.empty(capacity if shape.provenance else 0, device=device, dtype=torch.long)
        self.parent_id = torch.empty_like(self.node_id)
        self.sign_keys: dict[int, int] = {}
        self.eta_keys: dict[int, int] = {}
        self.alpha_keys: dict[int, int] = {}
        self.decision_width = 0

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Visit row allocations, excluding the shared query box and plan."""
        for name in ("S", "live", "free", "alpha", "eta", "lower_bound", "parent_margins",
                     "depth", "rev", "warm", "decisions", "node_id", "parent_id"):
            yield name, getattr(self, name)

    def can_store(self, batch: SubproblemBatch) -> bool:
        """Use the compatibility pool for unrelated alpha trees or alpha cohorts."""
        if batch.decision_literals is None or batch.decision_literals.shape[1] > self.shape.decisions:
            return False
        for lid, values in (batch.incremental_alpha or {}).items():
            if lid not in self.plan.layers or isinstance(values, MixedAlpha):
                return False
            assert isinstance(values, torch.Tensor)
            rows = values.shape[1] if values.ndim == 3 else 0
            if rows > self.shape.alpha_rows or self.alpha_keys.get(lid, rows) != rows:
                return False
        return True

    def _pack_signs(self, batch: SubproblemBatch) -> torch.Tensor:
        packed = self.S.new_zeros((len(batch), self.plan.padded_width))
        for lid, signs in (batch.split_signs or {}).items():
            layout = self.plan.layers[lid]
            packed[:, layout.span] = signs[:, 0, layout.neurons].to(torch.int8)
        return packed

    def _pack_state(self, batch: SubproblemBatch) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.alpha.new_zeros((len(batch), *self.alpha.shape[1:]))
        eta = self.eta.new_zeros((len(batch), *self.eta.shape[1:]))
        for lid, values in (batch.incremental_alpha or {}).items():
            assert isinstance(values, torch.Tensor)
            rows = values.unsqueeze(1) if values.ndim == 2 else values
            layer = self.plan.layers[lid]
            alpha[:, :rows.shape[1], layer.span] = rows.index_select(2, layer.neurons)
        for lid, values in (batch.incremental_eta or {}).items():
            layer = self.plan.layers[lid]
            eta[:, :values.shape[1], layer.span] = values.index_select(2, layer.neurons)
        return alpha, eta

    def stage(self, batch: SubproblemBatch, phases: PackedPhases | None = None) -> torch.Tensor:
        """Fill free slots; publish them only after all writes succeed."""
        slots = self.free[self.nfree - len(batch):self.nfree].to(torch.long)
        signs = phases.signs if phases is not None else self._pack_signs(batch)
        alpha, eta = self._pack_state(batch)
        assert batch.warm_state_present is not None and batch.decision_literals is not None
        self.S[slots] = signs
        self.alpha[slots] = alpha
        self.eta[slots] = eta
        self.lower_bound[slots] = batch.lower_bound if batch.lower_bound is not None else 0
        self.parent_margins[slots] = batch.parent_margins if batch.parent_margins is not None else 0
        self.depth[slots] = batch.depths.to(torch.int32)
        self.rev[slots] = (batch.propagation_revision.to(torch.int32)
                           if batch.propagation_revision is not None else -1)
        self.warm[slots] = batch.warm_state_present
        self.decisions[slots] = 0
        self.decisions[slots, :batch.decision_literals.shape[1]] = batch.decision_literals
        if self.shape.provenance:
            assert batch.node_id is not None and batch.parent_id is not None
            self.node_id[slots] = batch.node_id
            self.parent_id[slots] = batch.parent_id
        return slots

    def publish(
        self, batch: SubproblemBatch, slots: torch.Tensor, phases: PackedPhases | None = None,
    ) -> None:
        self.live[slots] = True
        self.nfree -= len(batch)
        self.update_sign_keys(batch)
        if phases is not None:
            for lid, rows in phases.keys.items():
                self.sign_keys[lid] = max(self.sign_keys.get(lid, 1), rows)
        self.eta_keys.update({lid: max(self.eta_keys.get(lid, 1), value.shape[1])
                              for lid, value in (batch.incremental_eta or {}).items()})
        for lid, value in (batch.incremental_alpha or {}).items():
            assert isinstance(value, torch.Tensor)
            self.alpha_keys[lid] = value.shape[1] if value.ndim == 3 else 0
        assert batch.decision_literals is not None
        self.decision_width = max(self.decision_width, batch.decision_literals.shape[1])

    def update_sign_keys(self, batch: SubproblemBatch) -> None:
        self.sign_keys.update({lid: max(self.sign_keys.get(lid, 1), value.shape[1])
                               for lid, value in (batch.split_signs or {}).items()})

    def release(self, slots: torch.Tensor) -> None:
        self.free[self.nfree:self.nfree + slots.numel()] = slots.to(torch.int32)
        self.live[slots] = False
        self.nfree += slots.numel()

    def reset_schema(self) -> None:
        self.sign_keys.clear()
        self.alpha_keys.clear()
        self.eta_keys.clear()
        self.decision_width = 0

    def _scatter(self, packed: torch.Tensor, lid: int) -> torch.Tensor:
        layer = self.plan.layers[lid]
        out = self.lb.new_zeros((*packed.shape[:-1], layer.neuron_to_col.numel()))
        out[..., layer.neurons] = packed[..., layer.span]
        return out

    def materialize(self, batch: SubproblemBatch, phases: PackedPhases) -> SubproblemBatch:
        """Decompress tentative children only when a legacy consumer needs them."""
        values = phases.signs.unsqueeze(1).to(self.lb.dtype)
        return replace(batch, split_signs={
            lid: self._scatter(values, lid).expand(-1, rows, -1)
            for lid, rows in phases.keys.items()
        })

    @torch.profiler.record_function("climb::branch")
    def split_neurons(
        self, batch: SubproblemBatch, layers: torch.Tensor, neurons: torch.Tensor,
        *, first_sign: int = 1,
    ) -> tuple[SubproblemBatch, torch.Tensor, PackedPhases]:
        """Fork compact signs, and stage the remaining child payload for the pool."""
        assert batch.decision_literals is not None
        k = layers.shape[1]
        n = len(batch)
        m = _state_spec_row_count(batch)
        columns = torch.empty_like(neurons)
        keys = {lid: values.shape[1] for lid, values in (batch.split_signs or {}).items()}
        for lid in torch.unique(layers).tolist():
            layout = self.plan.layers[lid]
            here = layers == lid
            columns[here] = layout.neuron_to_col[neurons[here]]
            keys.setdefault(lid, m)
        assert bool((columns >= 0).all()), "CLIMB invariant violated: split outside the root column plan"
        parent_signs = self._pack_signs(batch)
        assert not bool(parent_signs.gather(1, columns).any()), "CLIMB invariant violated: neuron already split"
        device = columns.device
        parent_index = torch.arange(n, device=device).repeat(2**k)
        children = _child_lanes(replace(batch, split_signs=None), parent_index, k)
        bits = (torch.arange(2**k, device=device)[:, None] >> torch.arange(k, device=device)) & 1
        polarity = (first_sign * (1 - 2 * bits))[:, None].expand(-1, n, -1).reshape(-1, k)
        signs = parent_signs[parent_index]
        target = columns[parent_index]
        signs.scatter_(1, target, polarity.to(torch.int8))
        added = self.plan.col_literal[target] * polarity
        children.decision_literals = torch.cat((batch.decision_literals[parent_index], added), dim=1)
        return children, parent_index, PackedPhases(signs, keys)

    def batch(self, slots: torch.Tensor, *, warm: bool = True) -> SubproblemBatch:
        """Adapt selected slots to the existing bound and propagation interfaces."""
        count = slots.numel()
        signs = self.S[slots].unsqueeze(1).to(self.lb.dtype) if self.sign_keys else None
        alpha: AlphaState = {}
        eta: dict[int, torch.Tensor] = {}
        if warm and self.alpha_keys:
            packed = self.alpha[slots]
            alpha = {lid: self._scatter(packed[:, :rows] if rows else packed[:, 0], lid)
                     for lid, rows in self.alpha_keys.items()}
        if warm and self.eta_keys:
            packed = self.eta[slots]
            eta = {lid: self._scatter(packed[:, :rows], lid) for lid, rows in self.eta_keys.items()}
        return SubproblemBatch(
            self.lb.expand(count, -1), self.ub.expand(count, -1), self.depth[slots].to(torch.long),
            incremental_alpha=alpha or None, incremental_eta=eta or None,
            split_signs={lid: self._scatter(signs, lid).expand(-1, rows, -1)
                         for lid, rows in self.sign_keys.items()} if signs is not None else None,
            lower_bound=self.lower_bound[slots], parent_margins=self.parent_margins[slots],
            propagation_revision=self.rev[slots].to(torch.long),
            decision_literals=self.decisions[slots, :self.decision_width],
            warm_state_present=self.warm[slots] if warm else None,
            node_id=self.node_id[slots] if self.shape.provenance else None,
            parent_id=self.parent_id[slots] if self.shape.provenance else None,
        )
