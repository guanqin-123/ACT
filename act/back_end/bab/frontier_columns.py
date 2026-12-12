# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).

"""Query-local column layout for the compact CLIMB frontier."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum

import torch

from act.back_end.bab.climb import LiteralCodec
from act.back_end.core import Bounds


class ColumnKind(IntEnum):
    """Activation semantics of a column, stored in ``ColumnPlan.col_kind``.

    RELU: two phases split at the column's breakpoint ``col_break`` (0 for a ReLU): the
    positive literal is z >= b, the negative literal z <= b. Branch, Lift, Merge and
    Fold implement only these two-phase columns.
    """

    RELU = 0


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
        # Literal IDs include stable neurons, so use the full codec range.
        literal_dtype = torch.int32 if sum(codec.widths) < 2**31 else torch.long
        return cls(
            layers=layers,
            col_layer=torch.cat([torch.full_like(layer.neurons, lid, dtype=torch.int32)
                                 for lid, layer in layers.items()]) if layers else index.to(torch.int32),
            col_neuron=torch.cat([layer.neurons for layer in layers.values()]) if layers else index,
            col_kind=torch.full((cursor,), ColumnKind.RELU, dtype=torch.int8, device=device),
            col_break=lower.new_zeros(cursor),
            col_literal=(torch.cat([layer.neurons + layer.literal_offset + 1
                                    for layer in layers.values()]) if layers else index).to(literal_dtype),
            padded_width=((cursor + 63) // 64) * 64,
        )
