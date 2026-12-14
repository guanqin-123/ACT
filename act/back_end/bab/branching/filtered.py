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
from act.back_end.bab.dual_probe import ProbeParents
from act.back_end.core import Net


_INTERCEPT_FLOOR = 1e-4
_ROWS_PER_PAIR = 4  # Primary and intercept candidates, each split into two phases.


@dataclass(frozen=True, slots=True)
class ProbePolicy:
    candidates: int
    reduce: Literal["min", "max"]
    top2: bool = False
    compact: bool = False
    learn: bool = False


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
    second = torch.where(strength > _INTERCEPT_FLOOR, alternative, runner_up)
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
    k = min(1 if policy.top2 else policy.candidates, main.shape[1], row_cap // _ROWS_PER_PAIR)
    if k < 1 or not parents.available:
        return NeuronChoices(layer_ids[best], neuron_ids[best], has_candidate)

    # Keep a finite BaBSR fallback even when both score families are zero.
    if policy.top2:
        ids, valid = _top2(main, backup, eligible, best, has_candidate)
    else:
        main_values, main_ids = main.masked_fill(~eligible, -torch.inf).topk(k, dim=1)
        backup_values, backup_ids = backup.masked_fill(~eligible, -torch.inf).topk(k, dim=1)
        ids = torch.cat((main_ids, backup_ids), dim=1)
        valid = torch.cat((torch.isfinite(main_values), backup_values > _INTERCEPT_FLOOR), dim=1)
        if policy.learn:
            valid[:, k:] &= torch.isfinite(backup_values)
    ids = torch.where(valid, ids, best.unsqueeze(1))
    del main, backup, eligible

    chunk = row_cap // (_ROWS_PER_PAIR * k)
    layer_widths = dict(zip(layers, widths, strict=True))
    probed: list[torch.Tensor] = []
    # Leave unprobed lanes false even when a partial batch hits the deadline.
    proven = None
    for start in range(0, lanes, chunk):
        if deadline is not None and time.monotonic() >= deadline:
            break
        stop = min(start + chunk, lanes)
        shortlist = ids[start:stop]
        outcome = parents.probe(
            net, layer_widths, layer_ids[shortlist], neuron_ids[shortlist],
            valid[start:stop], torch.arange(start, stop, device=device),
            compact=policy.compact, learn=policy.learn,
        )
        if outcome is None:
            if not probed:
                return NeuronChoices(layer_ids[best], neuron_ids[best], has_candidate)
            break
        slack, local_proofs = outcome
        probed.append(slack)
        if policy.learn and local_proofs is not None:
            if proven is None:
                proven = valid.new_zeros((lanes, 2 * k, 2))
            proven[start:stop].copy_(local_proofs)
    # Lanes left unprobed at the deadline score -inf and take the BaBSR choice.
    done = sum(scores.numel() for scores in probed)
    probed.append(parents.batch.lb.new_full((lanes * _ROWS_PER_PAIR * k - done,), -torch.inf))
    child_score = torch.cat(probed).reshape(lanes, 2 * k, 2)
    pair_score = child_score.amax(dim=2) if policy.reduce == "max" else child_score.amin(dim=2)
    pair_score = pair_score.masked_fill(~valid | ~torch.isfinite(pair_score), -torch.inf)
    measured = ids.gather(1, pair_score.argmax(dim=1, keepdim=True)).squeeze(1)
    winner = torch.where(torch.isfinite(pair_score.amax(dim=1)), measured, best)
    proofs = (layer_ids[ids], neuron_ids[ids], proven) if proven is not None else None
    return NeuronChoices(layer_ids[winner], neuron_ids[winner], has_candidate, proofs)
