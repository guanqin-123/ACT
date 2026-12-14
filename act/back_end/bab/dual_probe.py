# ===- Fixed dual ReLU probes  --------------------------------------------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# ===----------------------------------------------------------------------====#

from dataclasses import dataclass
from typing import cast

import torch

from act.back_end.bab.node import SubproblemBatch, _gather_optional_dict, slice_bounds_dict
from act.back_end.core import Bounds, Net
from act.back_end.solver.solver_dual import (
    AlphaState, DualBatchResult, DualSolver, _alpha_tree_gather_lanes, _clamp_phases,
    unproven_spec_rows,
)
from act.front_end.specs import OutKind


def _compact_probe_bounds(bounds: dict[int, Bounds], rows: torch.Tensor) -> dict[int, Bounds]:
    """Preserve shared root views and only gather genuinely lane-specific bounds.

    These views are read-only. The probe replaces each clamped entry with
    fresh storage via _clamp_phases, leaving the parent's bounds untouched.
    """
    def gather(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 1 or x.stride(0) == 0:
            return x[:1].expand(rows.numel(), *x.shape[1:])
        return x.index_select(0, rows.to(x.device))

    return {lid: Bounds(gather(b.lb), gather(b.ub)) for lid, b in bounds.items()}


@dataclass(frozen=True, slots=True)
class ProbeParents:
    """Adapt the parent solve to fixed-parameter child evaluations for kFSB."""

    batch: SubproblemBatch
    result: DualBatchResult | None
    rows: torch.Tensor
    out_kind: OutKind

    @property
    def available(self) -> bool:
        """Generic batch results may lack the state for a fixed dual pass."""
        return all(getattr(self.result, name, None) is not None
                   for name in ("c_rows", "thresholds", "reference_bounds"))

    def probe(
        self, net: Net, widths: dict[int, int],
        candidate_layers: torch.Tensor, candidate_neurons: torch.Tensor,
        candidate_valid: torch.Tensor, lane_ids: torch.Tensor,
        *, compact: bool = False, learn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Both children's worst (or best, for unsafe regions) row slack per candidate.

        ``candidate_*`` are ``[lanes, 2k]`` for the parent lanes ``lane_ids``; the
        score is flat in lane-major, candidate, direction order. Optional
        certificates have shape ``[lanes, 2k, 2]`` and use only the parent
        lane's own specification. No result means a score-only fallback.
        """
        result = self.result
        if (result is None or result.reference_bounds is None or result.c_rows is None
                or result.thresholds is None):
            return None
        per_lane = candidate_layers.shape[1]
        row_indices = lane_ids.repeat_interleave(2 * per_lane)
        origin = self.rows.index_select(0, row_indices)
        if compact:
            # The fixed dual replay needs only these three fields. Avoid gathering
            # input boxes, decision histories, lambda, IDs and frontier bookkeeping.
            batch = self.batch
            alpha = cast(AlphaState | None, _alpha_tree_gather_lanes(batch.incremental_alpha, row_indices))
            eta = _gather_optional_dict(batch.incremental_eta, row_indices)
            signs = _gather_optional_dict(batch.split_signs, row_indices)
            probe_bounds = _compact_probe_bounds(result.reference_bounds, origin)
        else:
            state = self.batch.select(row_indices)
            alpha, eta, signs = state.incremental_alpha, state.incremental_eta, state.split_signs
            probe_bounds = slice_bounds_dict(result.reference_bounds, origin)
        child_layers = candidate_layers.reshape(-1).repeat_interleave(2)
        child_neurons = candidate_neurons.reshape(-1).repeat_interleave(2)
        child_valid = candidate_valid.reshape(-1).repeat_interleave(2)
        if compact:
            # Device-side alternating signs avoid a host transfer on each pass.
            direction = self.batch.lb.new_ones(row_indices.shape)
            direction[1::2].neg_()
        else:
            direction = self.batch.lb.new_tensor((1, -1)).repeat(lane_ids.numel() * per_lane)

        # Clamp only the current ReLU's interval, not its ancestors. The parent's
        # eta multiplies only inherited literals; the new split has zero eta.
        for lid, width in widths.items():
            selected = (child_layers == lid) & child_valid
            added = direction.masked_fill(~selected, 0)
            phase = added.new_zeros((origin.numel(), width)).scatter_(
                1, child_neurons.masked_fill(~selected, 0).unsqueeze(1), added.unsqueeze(1),
            )
            inherited = signs.get(lid) if signs else None
            if inherited is not None:
                phase = phase + inherited[:, 0, :]
            probe_bounds[lid] = _clamp_phases(probe_bounds[lid], phase)
        for lid, inherited in (signs or {}).items():
            if lid not in widths:
                probe_bounds[lid] = _clamp_phases(probe_bounds[lid], inherited[:, 0, :])

        specs = result.thresholds.shape[1]
        objectives = result.c_rows.reshape(-1, specs, result.c_rows.shape[-1])
        replay = DualSolver().compute_certified_bound(
            net, probe_bounds, objectives.index_select(0, origin).flatten(0, 1),
            M=specs, alpha=alpha, eta=eta, split_signs=signs, _split_bounds_hardened=True,
        )
        # A conjunctive unsafe region is excluded by any row; all rows must hold
        # for a safety assertion. Rank on the dual bounds, not a common output box.
        if replay.dual_margins is None:
            return None
        margins = replay.dual_margins.reshape(-1, specs)
        thresholds = result.thresholds.index_select(0, origin)
        slack = margins - thresholds
        proofs = None
        if learn:
            # Never infer a proof from the ranking score. Match the solver's
            # per-row rounding band and strict treatment of closed unsafe sets.
            proven = ~unproven_spec_rows(
                slack, self.out_kind, torch.maximum(margins.abs(), thresholds.abs())
            )
            certified = proven.any(1) if self.out_kind == OutKind.UNSAFE_LINEAR else proven.all(1)
            certified &= child_valid & torch.isfinite(slack).all(1)
            proofs = certified.reshape(*candidate_valid.shape, 2)
        scores = slack.amax(dim=1) if self.out_kind == OutKind.UNSAFE_LINEAR else slack.amin(dim=1)
        return scores, proofs
