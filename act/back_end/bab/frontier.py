# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Query-local column layout and storage for the alternate CLIMB frontier."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace

import torch

from act.back_end.bab.frontier_columns import ColumnKind, ColumnPlan
from act.back_end.bab.node import SubproblemBatch, _child_lanes, _state_spec_row_count
from act.back_end.solver.solver_dual import AlphaState, MixedAlpha


@dataclass(frozen=True, slots=True)
class FrontierShape:
    """Per-slot dimensions that remain fixed for the search."""

    decisions: int
    eta_rows: int
    alpha_rows: int
    provenance: bool
    relations: int = 0
    """Root relation multipliers per spec row; their rows follow ``alpha_rows``."""
    stamps: bool = False
    """Keep the core revision at which each row's signs last changed (merge guard P1)."""

    def row_bytes(self, plan: ColumnPlan) -> int:
        scalar = plan.col_break.element_size()
        return (
            plan.padded_width * (1 + scalar * (self.alpha_rows + self.eta_rows))
            + scalar * self.alpha_rows * self.relations
            + self.decisions * plan.col_literal.element_size() + 2 * scalar + 2 * 4 + 2 + 16 * self.provenance
            + 4 + 8 + 4 * self.stamps
        )


@dataclass(frozen=True, slots=True)
class PackedPhases:
    """Child phases awaiting publication, with the legacy layer schema."""

    signs: torch.Tensor
    keys: Mapping[int, int]


def _is_root_box(box: torch.Tensor, root: torch.Tensor) -> bool:
    """Whether every row of ``box`` is the ``[1, D]`` root row; views of that row need no device read."""
    if box.stride(0) == 0 and box.data_ptr() == root.data_ptr():
        return True
    return bool(torch.equal(box, root.expand_as(box)))


class TensorFrontier:
    """Growable row storage; the pool owns reachability and slot order."""

    def __init__(self, plan: ColumnPlan, root: SubproblemBatch, shape: FrontierShape, capacity: int) -> None:
        if bool((plan.col_kind != ColumnKind.RELU).any()):
            raise NotImplementedError("the tensor frontier implements two-phase ReLU columns only")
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
        self.lam = root.lb.new_empty((capacity, shape.alpha_rows, shape.relations))
        self.lower_bound = root.lb.new_empty(capacity)
        self.parent_margins = root.lb.new_empty(capacity)
        self.depth = torch.empty(capacity, device=device, dtype=torch.int32)
        self.rev = torch.empty_like(self.depth)
        self.warm = torch.empty_like(self.live)
        self.decisions = plan.col_literal.new_empty((capacity, shape.decisions))
        self.node_id = torch.empty(capacity if shape.provenance else 0, device=device, dtype=torch.long)
        self.parent_id = torch.empty_like(self.node_id)
        self.stamp = torch.empty(capacity if shape.stamps else 0, device=device, dtype=torch.int32)
        self.sign_keys: dict[int, int] = {}
        self.eta_keys: dict[int, int] = {}
        self.alpha_keys: dict[int, int] = {}
        self.lam_rows = 0
        self.decision_width = 0

    def tensors(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Visit row allocations, excluding the shared query box and plan."""
        for name in ("S", "live", "free", "alpha", "eta", "lower_bound", "parent_margins",
                     "depth", "rev", "warm", "decisions", "node_id", "parent_id"):
            yield name, getattr(self, name)
        if self.shape.relations:
            yield "lam", self.lam
        if self.shape.stamps:
            yield "stamp", self.stamp

    def grow(self, capacity: int) -> int:
        """Replace the backing tensors without moving any existing slot."""
        extra = capacity - self.capacity
        assert extra > 0, "CLIMB invariant violated: slab growth must add slots"
        grown: dict[str, torch.Tensor] = {}
        copied = 0
        for name, old in self.tensors():
            if name == "free":
                new = old.new_empty(capacity)
                # Keep the old stack on top, including its reuse order.
                new[:extra] = torch.arange(capacity - 1, self.capacity - 1, -1,
                                           device=old.device, dtype=old.dtype)
                source, target = old[:self.nfree], new[extra:extra + self.nfree]
            elif old.shape[0] == self.capacity:
                new = old.new_empty((capacity, *old.shape[1:]))
                if name == "live":
                    new[self.capacity:] = False
                source, target = old, new[:self.capacity]
            else:
                continue  # Optional provenance is not allocated.
            target.copy_(source)
            copied += source.numel() * source.element_size()
            grown[name] = new
        # Commit only after all replacement allocations and copies succeed.
        for name, new in grown.items():
            setattr(self, name, new)
        self.capacity = capacity
        self.nfree += extra
        return copied

    def can_store(self, batch: SubproblemBatch) -> bool:
        """Use the compatibility pool for own input boxes, unrelated alpha trees or alpha cohorts.

        The slab keeps one input box, the root's, and rebuilds every row with it; rows of an
        input split own a narrower box and would come back widened to the root.
        """
        if not (_is_root_box(batch.lb, self.lb) and _is_root_box(batch.ub, self.ub)):
            return False
        if batch.decision_literals is None or batch.decision_literals.shape[1] > self.shape.decisions:
            return False
        for lid, values in (batch.incremental_alpha or {}).items():
            if lid not in self.plan.layers or isinstance(values, MixedAlpha):
                return False
            assert isinstance(values, torch.Tensor)
            rows = values.shape[1] if values.ndim == 3 else 0
            if rows > self.shape.alpha_rows or self.alpha_keys.get(lid, rows) != rows:
                return False
        lam = batch.incremental_lambda
        return lam is None or (lam.shape[1] <= self.shape.alpha_rows and lam.shape[2] == self.shape.relations)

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
        width = batch.decision_literals.shape[1]
        assert width <= self.shape.decisions, "CLIMB invariant violated: slab decision width exceeded"
        self.S[slots] = signs
        self.alpha[slots] = alpha
        self.eta[slots] = eta
        if self.shape.relations:
            lam = self.lam.new_zeros((len(batch), *self.lam.shape[1:]))
            if batch.incremental_lambda is not None:
                lam[:, :batch.incremental_lambda.shape[1]] = batch.incremental_lambda
            self.lam[slots] = lam
        self.lower_bound[slots] = batch.lower_bound if batch.lower_bound is not None else 0
        self.parent_margins[slots] = batch.parent_margins if batch.parent_margins is not None else 0
        self.depth[slots] = batch.depths.to(torch.int32)
        self.rev[slots] = (batch.propagation_revision.to(torch.int32)
                           if batch.propagation_revision is not None else -1)
        self.warm[slots] = batch.warm_state_present
        self.decisions[slots] = 0
        self.decisions[slots, :width] = batch.decision_literals.to(self.decisions.dtype)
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
        if batch.incremental_lambda is not None:
            self.lam_rows = max(self.lam_rows, batch.incremental_lambda.shape[1])
        assert batch.decision_literals is not None
        self.decision_width = max(self.decision_width, batch.decision_literals.shape[1])

    def update_sign_keys(self, batch: SubproblemBatch) -> None:
        self.sign_keys.update({lid: max(self.sign_keys.get(lid, 1), value.shape[1])
                               for lid, value in (batch.split_signs or {}).items()})

    def release(self, slots: torch.Tensor) -> None:
        self.live[slots] = False
        self.return_slots(slots)

    def return_slots(self, slots: torch.Tensor) -> None:
        """Put slots that are no longer live back on the free stack."""
        self.free[self.nfree:self.nfree + slots.numel()] = slots.to(torch.int32)
        self.nfree += slots.numel()

    def reset_schema(self) -> None:
        self.sign_keys.clear()
        self.alpha_keys.clear()
        self.eta_keys.clear()
        self.lam_rows = 0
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
            incremental_lambda=self.lam[slots, :self.lam_rows] if warm and self.lam_rows else None,
            split_signs={lid: self._scatter(signs, lid).expand(-1, rows, -1)
                         for lid, rows in self.sign_keys.items()} if signs is not None else None,
            lower_bound=self.lower_bound[slots], parent_margins=self.parent_margins[slots],
            propagation_revision=self.rev[slots].to(torch.long),
            decision_literals=self.decisions[slots, :self.decision_width].to(torch.long),
            warm_state_present=self.warm[slots] if warm else None,
            node_id=self.node_id[slots] if self.shape.provenance else None,
            parent_id=self.parent_id[slots] if self.shape.provenance else None,
        )
