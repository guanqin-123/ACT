# ===- Filtered ReLU branching --------------------------------------------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# ===----------------------------------------------------------------------====#

import time
from dataclasses import dataclass
from typing import Literal

import torch

from act.back_end.bab.branching.branching import BranchingScores
from act.back_end.bab.node import SubproblemBatch, slice_bounds_dict
from act.back_end.core import Net
from act.back_end.solver.solver_dual import DualBatchResult, DualSolver, _clamp_phases
from act.front_end.specs import OutKind


@dataclass(frozen=True, slots=True)
class ProbePolicy:
    candidates: int
    reduce: Literal["min", "max"]


@dataclass(frozen=True, slots=True)
class ProbeParents:
    batch: SubproblemBatch
    result: DualBatchResult
    rows: torch.Tensor
    out_kind: OutKind


@dataclass(frozen=True, slots=True)
class NeuronChoices:
    layers: torch.Tensor
    neurons: torch.Tensor
    valid: torch.Tensor


def filtered_choices(
    net: Net, parents: ProbeParents, scores: BranchingScores, policy: ProbePolicy,
    *, row_cap: int, deadline: float | None = None,
) -> NeuronChoices | None:
    """Score lane-major candidate pairs with fixed-parameter dual passes.

    ``row_cap`` is a hard bound on the rows of one pass: every lane probes a
    shortlist of up to ``row_cap // 4`` candidates (four rows each), a wide
    frontier is probed in several passes of whole lanes, and with fewer than
    four rows every lane takes the BaBSR choice. Lanes not yet probed when
    ``deadline`` (``time.monotonic``) passes also take the BaBSR choice.
    """
    primary = scores.per_layer
    intercept = scores.intercept_per_layer
    if not primary or not intercept:
        return None
    lanes = parents.batch.batch_size
    device = parents.batch.lb.device
    layers = tuple(primary)
    widths = tuple(primary[lid].shape[1] for lid in layers)
    layer_ids = torch.cat([
        torch.full((width,), lid, device=device, dtype=torch.long)
        for lid, width in zip(layers, widths, strict=True)
    ])
    neuron_ids = torch.cat([torch.arange(width, device=device) for width in widths])
    main = torch.cat(tuple(primary.values()), dim=1)
    backup = torch.cat([intercept[lid] for lid in layers], dim=1)
    eligible = torch.isfinite(main)
    best = main.masked_fill(~eligible, -torch.inf).argmax(dim=1)
    # Two shortlists (primary and intercept), two children per entry: one lane
    # needs 4k probe rows, and row_cap is a hard bound on the rows of one pass.
    k = min(policy.candidates, main.shape[1], row_cap // 4)
    result = parents.result
    if k < 1 or result.c_rows is None or result.thresholds is None or result.reference_bounds is None:
        return NeuronChoices(layer_ids[best], neuron_ids[best], eligible.any(dim=1))

    # Keep a finite BaBSR fallback even when both score families are zero.
    main_values, main_ids = main.masked_fill(~eligible, -torch.inf).topk(k, dim=1)
    backup_values, backup_ids = backup.masked_fill(~eligible, -torch.inf).topk(k, dim=1)
    ids = torch.cat((main_ids, backup_ids), dim=1)
    valid = torch.cat((torch.isfinite(main_values), backup_values > 1e-4), dim=1)
    ids = torch.where(valid, ids, best.unsqueeze(1))

    chunk = row_cap // (4 * k)
    probed: list[torch.Tensor] = []
    for start in range(0, lanes, chunk):
        if deadline is not None and time.monotonic() >= deadline:
            break
        probed.append(_probe_children(
            net, parents, primary, layer_ids[ids[start:start + chunk]],
            neuron_ids[ids[start:start + chunk]], valid[start:start + chunk],
            torch.arange(start, min(start + chunk, lanes), device=device),
        ))
    # Lanes left unprobed at the deadline score -inf and take the BaBSR choice.
    done = sum(scores.numel() for scores in probed)
    probed.append(parents.batch.lb.new_full((lanes * 4 * k - done,), -torch.inf))
    child_score = torch.cat(probed).reshape(lanes, 2 * k, 2)
    pair_score = child_score.amax(dim=2) if policy.reduce == "max" else child_score.amin(dim=2)
    pair_score = pair_score.masked_fill(~valid | ~torch.isfinite(pair_score), -torch.inf)
    measured = ids.gather(1, pair_score.argmax(dim=1, keepdim=True)).squeeze(1)
    winner = torch.where(torch.isfinite(pair_score.amax(dim=1)), measured, best)
    return NeuronChoices(layer_ids[winner], neuron_ids[winner], eligible.any(dim=1))


def _probe_children(
    net: Net, parents: ProbeParents, primary: dict[int, torch.Tensor],
    candidate_layers: torch.Tensor, candidate_neurons: torch.Tensor,
    candidate_valid: torch.Tensor, lane_ids: torch.Tensor,
) -> torch.Tensor:
    """Both children's worst (or best, for unsafe regions) row slack per candidate.

    ``candidate_*`` are ``[lanes, 2k]`` for the parent lanes ``lane_ids``; the
    result is ``[lanes * 2k * 2]`` in lane-major, candidate, direction order.
    """
    result = parents.result
    assert result.c_rows is not None and result.thresholds is not None
    assert result.reference_bounds is not None
    per_lane = candidate_layers.shape[1]
    row_indices = lane_ids.repeat_interleave(2 * per_lane)
    origin = parents.rows.index_select(0, row_indices)
    state = parents.batch.select(row_indices)
    probe_bounds = slice_bounds_dict(result.reference_bounds, origin)
    child_layers = candidate_layers.reshape(-1).repeat_interleave(2)
    child_neurons = candidate_neurons.reshape(-1).repeat_interleave(2)
    child_valid = candidate_valid.reshape(-1).repeat_interleave(2)
    direction = parents.batch.lb.new_tensor((1, -1)).repeat(lane_ids.numel() * per_lane)
    layers = tuple(primary)
    widths = tuple(primary[lid].shape[1] for lid in layers)

    # Clamp only the current ReLU's interval, not its ancestors. The parent's
    # eta multiplies only inherited literals; the new split has zero eta.
    for lid, width in zip(layers, widths, strict=True):
        selected = (child_layers == lid) & child_valid
        added = direction.masked_fill(~selected, 0)
        phase = added.new_zeros((origin.numel(), width)).scatter_(
            1, child_neurons.masked_fill(~selected, 0).unsqueeze(1), added.unsqueeze(1),
        )
        inherited = state.split_signs.get(lid) if state.split_signs else None
        if inherited is not None:
            phase = phase + inherited[:, 0, :]
        probe_bounds[lid] = _clamp_phases(probe_bounds[lid], phase)
    for lid, inherited in (state.split_signs or {}).items():
        if lid not in primary:
            probe_bounds[lid] = _clamp_phases(probe_bounds[lid], inherited[:, 0, :])

    specs = result.thresholds.shape[1]
    objectives = result.c_rows.reshape(-1, specs, result.c_rows.shape[-1])
    replay = DualSolver().compute_certified_bound(
        net, probe_bounds, objectives.index_select(0, origin).flatten(0, 1),
        M=specs, alpha=state.incremental_alpha, eta=state.incremental_eta,
        split_signs=state.split_signs, _split_bounds_hardened=True,
    )
    # A conjunctive unsafe region is excluded by any row; all rows must hold
    # for a safety assertion. Rank on the dual bounds, not a common output box.
    assert replay.dual_margins is not None
    slack = replay.dual_margins.reshape(-1, specs) - result.thresholds.index_select(0, origin)
    return slack.amax(dim=1) if parents.out_kind == OutKind.UNSAFE_LINEAR else slack.amin(dim=1)
