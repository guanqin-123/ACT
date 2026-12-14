# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Root relations between ReLU neurons: pairs with ``lb(z_i - z_j) > 0`` at the root.

Every activation-split row's region lies in the root's, so a relation proved at the
root holds in every row (L2): the sign pair ``{z_j >= 0, z_i <= 0}`` is empty, a core
that needs no pass, and ``r_j <= r_i`` adds ``lambda * (r_j - r_i)`` to any bound.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import torch

from act.back_end.core import Bounds, Net
from act.back_end.layer_schema import LayerKind
from act.back_end.bab.relation_replay import dense_prefix, difference_lower_bounds, trusted_input
from act.back_end.solver.solver_dual import RelationTerm, certification_tolerance
from act.config.config import DualConfig

logger = logging.getLogger(__name__)

# Random root inputs that order a candidate pair; the box center is added.
ORDER_SAMPLES = 2048
# Leading samples that screen all pairs; only pairs they order see every sample.
_PROBE_SAMPLES = 128
# Upper bound on elements of one pairwise sample-gap tile.
_GAP_TILE_ELEMENTS = 1 << 22


def _kind(net: Net, lid: int) -> str:
    kind = net.by_id[lid].kind
    return kind.upper() if isinstance(kind, str) else kind


@dataclass(frozen=True)
class RelationSearch:
    """Relations found at the root, with the counts of each selection stage."""

    term: RelationTerm
    stats: dict[str, int | float]
    skipped: dict[int, str] = field(default_factory=dict)


def _skip_reason(net: Net, lid: int, root_bounds: Mapping[int, Bounds]) -> str | None:
    """Why layer ``lid`` gets no relations, or ``None`` when L2 applies there."""
    if _kind(net, lid) != LayerKind.RELU.value:
        return f"kind {_kind(net, lid)} has no literal columns"
    preds = net.preds.get(lid, [])
    if len(preds) != 1:
        return f"{len(preds)} predecessors"
    if root_bounds[lid].lb.ndim != 2 or root_bounds[lid].lb.shape[0] != 1:
        return "root bounds are not a single row"
    if _kind(net, preds[0]) != LayerKind.DENSE:
        return "no independent replay for this predecessor"
    return None


def sample_preactivations(
    net: Net, box: Bounds, layer_ids: list[int], inputs: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """Concrete pre-activations ``[S, n]`` of ReLU layers at ``inputs`` inside ``box``."""
    from act.back_end.verifier import gather_input_spec_layers
    from act.pipeline.verification.act2torch import ActGraphModule
    from act.util.counterexample import (
        check_input_specs_batched, concrete_forward, get_concrete_model,
    )

    inside = check_input_specs_batched(inputs, gather_input_spec_layers(net))
    inputs = inputs[inside]
    model = get_concrete_model(net, inputs)
    graph = next(module for module in model.modules() if isinstance(module, ActGraphModule))
    captured: dict[int, torch.Tensor] = {}

    def record(lid: int):
        def hook(_module: torch.nn.Module, args: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            captured[lid] = args[0].detach().flatten(1)
        return hook

    handles = [graph.layers[str(lid)].register_forward_hook(record(lid))
               for lid in layer_ids if str(lid) in graph.layers]
    try:
        concrete_forward(model, inputs)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def root_inputs(box: Bounds, count: int, seed: int) -> torch.Tensor:
    """The box center and ``count`` uniform inputs, from a local generator."""
    generator = torch.Generator().manual_seed(seed)
    lb, ub = box.lb.cpu(), box.ub.cpu()
    uniform = torch.rand((count, *lb.shape[1:]), generator=generator, dtype=lb.dtype, device="cpu")
    samples = torch.cat(((lb + ub) / 2, lb + (ub - lb) * uniform))
    return samples.to(box.lb.device)


def _ranked_candidates(samples: torch.Tensor, cap: int) -> tuple[torch.Tensor, int, int]:
    """Rank by minimum sampled gap. No candidate is a certificate."""
    if not samples.shape[0] or not torch.isfinite(samples).all():
        raise ArithmeticError("empty or nonfinite samples")
    probe = samples[:_PROBE_SAMPLES]
    width = samples.shape[1]
    tile = max(1, _GAP_TILE_ELEMENTS // max(1, probe.shape[0] * width))
    screened = []
    for start in range(0, width, tile):
        rows = torch.arange(start, min(start + tile, width), device=samples.device)
        valid = (probe[:, rows, None] - probe[:, None, :]).amin(0) > 0
        first, second = torch.where(valid)
        screened.append(torch.stack((rows[first], second), dim=1))
    pairs = torch.cat(screened)
    chunk = max(1, _GAP_TILE_ELEMENTS // samples.shape[0])
    gap = torch.cat([
        (samples[:, part[:, 0]] - samples[:, part[:, 1]]).amin(0)
        for part in pairs.split(chunk)
    ]) if pairs.shape[0] else samples.new_empty(0)
    ordered = torch.isfinite(gap) & (gap > 0)
    pairs, gap = pairs[ordered], gap[ordered]
    order = torch.topk(gap, min(cap, gap.numel())).indices
    return pairs[order], len(gap), int((~ordered).sum())


def _admit(lower: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    # Keep the original solver precision's strict band without rounding the
    # lower endpoint up to that precision.
    bound = torch.from_numpy(lower)
    band = certification_tolerance(bound.to(dtype))
    return torch.isfinite(bound) & torch.isfinite(band) & (bound > band.double())


def _rejection_reason(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "timed_out"
    return "nonfinite" if isinstance(exc, ArithmeticError) else "untrusted"


def _prove_layer(net: Net, lid: int, root: tuple[int, np.ndarray, np.ndarray], dtype: torch.dtype,
                 width: int, candidates: torch.Tensor, deadline: float,
                 totals: dict[str, int]) -> torch.Tensor:
    steps = dense_prefix(net, lid, root, dtype, deadline)
    if steps[-1].weight.shape[0] != width:
        raise ValueError("root width mismatch")
    # Only integer identifiers cross back to the solver. Every comparison
    # against a proof endpoint (including the strict band) stays on the host.
    host = candidates.detach().cpu()
    indices = host.numpy()
    direct = difference_lower_bounds(steps, indices, deadline, backward=False)
    keep = _admit(direct, dtype)
    direct_count = int(keep.sum())
    unresolved = torch.where(~keep)[0]
    if len(steps) > 1 and len(unresolved):
        lower = difference_lower_bounds(steps, indices[unresolved.numpy()], deadline, backward=True)
        keep[unresolved] = _admit(lower, dtype)
        totals["bounded_rows"] += len(unresolved)
    totals["interval_pairs"] += direct_count
    totals["backward_pairs"] += int(keep.sum()) - direct_count
    totals["insufficient_gap"] += int((~keep).sum())
    return host[keep].to(device=candidates.device)


def find_root_relations(
    net: Net, root_bounds: dict[int, Bounds], box: Bounds, *, cap: int, dual_config: DualConfig,
    deadline: float = float("inf"),
) -> RelationSearch:
    """Use search bounds for shortlisting only. Replay from the full specification.

    Keep the dual_config argument for callers. The proof does not trust a dual
    run on externally supplied bounds, even when that run reports success.
    """
    started = time.monotonic()
    relu_ids = [layer.id for layer in net.layers
                if layer.kind == LayerKind.RELU and layer.id in root_bounds]
    skipped = {lid: reason for lid in relu_ids
               if (reason := _skip_reason(net, lid, root_bounds)) is not None}
    eligible = [lid for lid in relu_ids if lid not in skipped]
    pairs: dict[int, torch.Tensor] = {}
    offsets: dict[int, int] = {}
    totals = dict.fromkeys(("unstable", "sample_ordered", "sample_conflicts", "candidates",
                           "interval_pairs", "bounded_rows", "backward_pairs", "insufficient_gap",
                           "untrusted", "nonfinite", "timed_out", "pairs"), 0)
    try:
        if not started < deadline:
            raise TimeoutError("expired before sampling")
        root = trusted_input(net, box)
        if not time.monotonic() < deadline:
            raise TimeoutError("expired before sampling")
        samples = (sample_preactivations(net, box, eligible, root_inputs(box, ORDER_SAMPLES, 0))
                   if eligible else {})
    except (ArithmeticError, TimeoutError, ValueError, KeyError, TypeError, RuntimeError, StopIteration, IndexError) as exc:
        totals[_rejection_reason(exc)] += len(eligible)
        skipped.update({lid: str(exc) for lid in eligible})
        eligible = []
    for lid in eligible:
        if not time.monotonic() < deadline:
            totals["timed_out"] += 1
            skipped[lid] = "expired before ranking"
            continue
        bounds = root_bounds[lid]
        try:
            lb, ub = bounds.lb.flatten(1)[0], bounds.ub.flatten(1)[0]
            if (lb.device != box.lb.device or ub.device != lb.device
                    or lb.dtype != box.lb.dtype or ub.dtype != lb.dtype
                    or lb.shape != ub.shape or bounds.lb.shape != bounds.ub.shape
                    or lid not in samples or samples[lid].device != lb.device
                    or samples[lid].dtype != lb.dtype or samples[lid].ndim != 2
                    or samples[lid].shape[1] != lb.numel()):
                raise ValueError("incompatible bounds or missing activation")
            if not bool((torch.isfinite(lb) & torch.isfinite(ub) & (lb <= ub)).all()):
                raise ArithmeticError("invalid search bounds")
            unstable = torch.where((lb < 0) & (ub > 0))[0]
            totals["unstable"] += len(unstable)
            if len(unstable) < 2:
                continue
            local, ordered, conflicts = _ranked_candidates(samples[lid][:, unstable], cap)
            totals["sample_ordered"] += ordered
            totals["sample_conflicts"] += conflicts
            totals["candidates"] += len(local)
            if not len(local):
                continue
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                accepted = _prove_layer(net, lid, root, lb.dtype, lb.numel(), unstable[local],
                                        deadline, totals)
            if len(accepted):
                offsets[lid] = totals["pairs"]
                pairs[lid] = accepted
                totals["pairs"] += len(accepted)
            logger.info("CLIMB relations layer %d: %d unstable, %d sample-ordered, "
                        "%d candidates, %d kept", lid, len(unstable), ordered, len(local), len(accepted))
        except (ArithmeticError, TimeoutError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            totals[_rejection_reason(exc)] += 1
            skipped[lid] = str(exc)
    if not time.monotonic() < deadline:
        # No partial admission on an expired search.
        pairs.clear()
        offsets.clear()
        totals.update(timed_out=max(1, totals["timed_out"]), pairs=0, interval_pairs=0, backward_pairs=0)
    for lid, reason in skipped.items():
        logger.info("CLIMB relations skip layer %d: %s", lid, reason)
    stats: dict[str, int | float] = {f"climb_relation_{key}": value for key, value in totals.items()}
    stats.update(climb_relation_layers=len(pairs), climb_relation_skipped_layers=len(skipped),
                 climb_relation_time_s=time.monotonic() - started)
    return RelationSearch(RelationTerm(pairs, offsets, totals["pairs"]), stats, skipped)


def relation_core_literals(term: RelationTerm, codec) -> torch.Tensor:
    """The empty sign pair ``{z_j >= 0, z_i <= 0}`` of every relation, as literal rows."""
    rows = []
    for lid, pairs in term.pairs.items():
        layer = torch.full_like(pairs[:, 0], lid)
        rows.append(torch.stack((
            codec.encode_tensor(layer, pairs[:, 1], torch.ones_like(pairs[:, 1])),
            codec.encode_tensor(layer, pairs[:, 0], -torch.ones_like(pairs[:, 0])),
        ), dim=1))
    if not rows:
        return torch.zeros((0, 2), dtype=torch.long)
    return torch.cat(rows)
