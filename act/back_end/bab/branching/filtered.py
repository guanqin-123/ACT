# ===- Filtered ReLU branching --------------------------------------------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# ===----------------------------------------------------------------------====#

import time
from dataclasses import dataclass
from typing import Literal, cast

import torch

from act.back_end.bab.branching.branching import BranchingScores
from act.back_end.bab.node import SubproblemBatch, _gather_optional_dict, slice_bounds_dict
from act.back_end.core import Bounds, Net
from act.back_end.solver.solver_dual import (
    AlphaState, DualBatchResult, DualSolver, _alpha_tree_gather_lanes, _clamp_phases,
    unproven_spec_rows,
)
from act.front_end.specs import OutKind


@dataclass(frozen=True, slots=True)
class ProbePolicy:
    candidates: int
    reduce: Literal["min", "max"]
    top2: bool = False
    compact: bool = False
    learn: bool = False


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
    # (candidate layer, candidate neuron, certified [+phase, -phase]).
    # A proof applies only inside its parent lane and for that lane's spec.
    proofs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def _top2(
    main: torch.Tensor, backup: torch.Tensor, eligible: torch.Tensor,
    best: torch.Tensor, has_candidate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the best primary and a distinct competitor in each lane.

    Prefer the strongest remaining intercept above the usual noise floor,
    otherwise compare against the primary runner-up. Both score buffers are
    private concatenations. Fixed-size padding avoids a CUDA-to-host sync to
    count singleton lanes. A padded slot never participates in selection.
    """
    excluded = best.unsqueeze(1)
    backup.masked_fill_(~eligible | ~torch.isfinite(backup), -torch.inf)
    backup.scatter_(1, excluded, -torch.inf)
    strength, alternative = backup.max(dim=1)
    main.scatter_(1, excluded, -torch.inf)
    second_value, runner_up = main.max(dim=1)
    second = torch.where(strength > 1e-4, alternative, runner_up)
    ids = torch.stack((best, second), dim=1)
    valid = torch.stack((has_candidate, torch.isfinite(second_value)), dim=1)
    return ids, valid


def filtered_choices(
    net: Net, parents: ProbeParents, scores: BranchingScores, policy: ProbePolicy,
    *, row_cap: int, deadline: float | None = None,
) -> NeuronChoices | None:
    """Score lane-major candidate pairs with fixed-parameter dual passes.

    ``row_cap`` is a hard bound on the rows of one pass: every lane probes a
    shortlist of up to ``row_cap // 4`` candidate pairs (one pair in top2 mode), a wide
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
    if policy.top2:
        main.masked_fill_(~eligible, -torch.inf)
        strength, best = main.max(dim=1)
        has_candidate = torch.isfinite(strength)
    else:
        best = main.masked_fill(~eligible, -torch.inf).argmax(dim=1)
        has_candidate = eligible.any(dim=1)
    # Two shortlists (primary and intercept), two children per entry: one lane
    # needs 4k probe rows, and row_cap is a hard bound on the rows of one pass.
    k = min(1 if policy.top2 else policy.candidates, main.shape[1], row_cap // 4)
    result = parents.result
    if k < 1 or result.c_rows is None or result.thresholds is None or result.reference_bounds is None:
        return NeuronChoices(layer_ids[best], neuron_ids[best], has_candidate)

    # Keep a finite BaBSR fallback even when both score families are zero.
    if policy.top2:
        ids, valid = _top2(main, backup, eligible, best, has_candidate)
    else:
        main_values, main_ids = main.masked_fill(~eligible, -torch.inf).topk(k, dim=1)
        backup_values, backup_ids = backup.masked_fill(~eligible, -torch.inf).topk(k, dim=1)
        ids = torch.cat((main_ids, backup_ids), dim=1)
        valid = torch.cat((torch.isfinite(main_values), backup_values > 1e-4), dim=1)
        if policy.learn:
            valid[:, k:] &= torch.isfinite(backup_values)
    ids = torch.where(valid, ids, best.unsqueeze(1))
    del main, backup, eligible

    chunk = row_cap // (4 * k)
    probed: list[torch.Tensor] = []
    # Leave unprobed lanes false even when a partial batch hits the deadline.
    proven = valid.new_zeros((lanes, 2 * k, 2)) if policy.learn else None
    for start in range(0, lanes, chunk):
        if deadline is not None and time.monotonic() >= deadline:
            break
        probed.append(_probe_children(
            net, parents, primary, layer_ids[ids[start:start + chunk]],
            neuron_ids[ids[start:start + chunk]], valid[start:start + chunk],
            torch.arange(start, min(start + chunk, lanes), device=device),
            compact=policy.compact,
            proof_out=proven[start:start + chunk] if proven is not None else None,
        ))
    # Lanes left unprobed at the deadline score -inf and take the BaBSR choice.
    done = sum(scores.numel() for scores in probed)
    probed.append(parents.batch.lb.new_full((lanes * 4 * k - done,), -torch.inf))
    child_score = torch.cat(probed).reshape(lanes, 2 * k, 2)
    pair_score = child_score.amax(dim=2) if policy.reduce == "max" else child_score.amin(dim=2)
    pair_score = pair_score.masked_fill(~valid | ~torch.isfinite(pair_score), -torch.inf)
    measured = ids.gather(1, pair_score.argmax(dim=1, keepdim=True)).squeeze(1)
    winner = torch.where(torch.isfinite(pair_score.amax(dim=1)), measured, best)
    proofs = (layer_ids[ids], neuron_ids[ids], proven) if proven is not None else None
    return NeuronChoices(layer_ids[winner], neuron_ids[winner], has_candidate, proofs)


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


def _probe_children(
    net: Net, parents: ProbeParents, primary: dict[int, torch.Tensor],
    candidate_layers: torch.Tensor, candidate_neurons: torch.Tensor,
    candidate_valid: torch.Tensor, lane_ids: torch.Tensor,
    *, compact: bool = False, proof_out: torch.Tensor | None = None,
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
    if compact:
        # The fixed dual replay needs only these three fields. Avoid gathering
        # input boxes, decision histories, lambda, IDs and frontier bookkeeping.
        batch = parents.batch
        alpha = cast(AlphaState | None, _alpha_tree_gather_lanes(batch.incremental_alpha, row_indices))
        eta = _gather_optional_dict(batch.incremental_eta, row_indices)
        signs = _gather_optional_dict(batch.split_signs, row_indices)
        probe_bounds = _compact_probe_bounds(result.reference_bounds, origin)
    else:
        state = parents.batch.select(row_indices)
        alpha, eta, signs = state.incremental_alpha, state.incremental_eta, state.split_signs
        probe_bounds = slice_bounds_dict(result.reference_bounds, origin)
    child_layers = candidate_layers.reshape(-1).repeat_interleave(2)
    child_neurons = candidate_neurons.reshape(-1).repeat_interleave(2)
    child_valid = candidate_valid.reshape(-1).repeat_interleave(2)
    if compact:
        # Device-side alternating signs avoid a host transfer on each pass.
        direction = parents.batch.lb.new_ones(row_indices.shape)
        direction[1::2].neg_()
    else:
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
        inherited = signs.get(lid) if signs else None
        if inherited is not None:
            phase = phase + inherited[:, 0, :]
        probe_bounds[lid] = _clamp_phases(probe_bounds[lid], phase)
    for lid, inherited in (signs or {}).items():
        if lid not in primary:
            probe_bounds[lid] = _clamp_phases(probe_bounds[lid], inherited[:, 0, :])

    specs = result.thresholds.shape[1]
    objectives = result.c_rows.reshape(-1, specs, result.c_rows.shape[-1])
    replay = DualSolver().compute_certified_bound(
        net, probe_bounds, objectives.index_select(0, origin).flatten(0, 1),
        M=specs, alpha=alpha, eta=eta, split_signs=signs, _split_bounds_hardened=True,
    )
    # A conjunctive unsafe region is excluded by any row; all rows must hold
    # for a safety assertion. Rank on the dual bounds, not a common output box.
    assert replay.dual_margins is not None
    margins = replay.dual_margins.reshape(-1, specs)
    thresholds = result.thresholds.index_select(0, origin)
    slack = margins - thresholds
    if proof_out is not None:
        # Never infer a proof from the ranking score. Match the solver's
        # per-row rounding band and strict treatment of closed unsafe sets.
        proven = ~unproven_spec_rows(
            slack, parents.out_kind, torch.maximum(margins.abs(), thresholds.abs())
        )
        certified = proven.any(1) if parents.out_kind == OutKind.UNSAFE_LINEAR else proven.all(1)
        certified &= child_valid & torch.isfinite(slack).all(1)
        proof_out.copy_(certified.reshape_as(proof_out))
    return slack.amax(dim=1) if parents.out_kind == OutKind.UNSAFE_LINEAR else slack.amin(dim=1)
