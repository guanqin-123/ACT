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

import torch

from act.back_end.core import Bounds, Net
from act.back_end.layer_schema import LayerKind
from act.back_end.solver.solver_dual import DualSolver, RelationTerm, certification_tolerance
from act.config.config import DualConfig

logger = logging.getLogger(__name__)

# Random root inputs that order a candidate pair; the box center is added.
ORDER_SAMPLES = 2048
# Leading samples that screen all pairs; only pairs they order see every sample.
_PROBE_SAMPLES = 128
# Upper bound on elements of one pairwise sample-gap tile.
_GAP_TILE_ELEMENTS = 1 << 22
# Optimizer iterations of the difference-row pass, as root refinement uses.
_DIFFERENCE_ITERS = 20
_DIFFERENCE_ROWS_PER_CALL = 4096
# Kinds whose outputs are piecewise linear in their inputs. A relation layer and
# its whole ancestor cone must use only these, so the pair's root bound needs no
# product or smooth relaxation.
_PIECEWISE_LINEAR_KINDS = frozenset(kind.value for kind in (
    LayerKind.INPUT, LayerKind.INPUT_SPEC, LayerKind.DENSE, LayerKind.BN,
    LayerKind.CONV1D, LayerKind.CONV2D, LayerKind.CONV3D, LayerKind.CONVTRANSPOSE2D,
    LayerKind.MAXPOOL1D, LayerKind.MAXPOOL2D, LayerKind.MAXPOOL3D,
    LayerKind.AVGPOOL1D, LayerKind.AVGPOOL2D, LayerKind.AVGPOOL3D, LayerKind.ADAPTIVEAVGPOOL2D,
    LayerKind.RELU, LayerKind.LRELU, LayerKind.ADD, LayerKind.SUB, LayerKind.SCALE,
    LayerKind.BIAS, LayerKind.CONCAT, LayerKind.RESHAPE, LayerKind.FLATTEN,
    LayerKind.TRANSPOSE, LayerKind.SQUEEZE, LayerKind.UNSQUEEZE,
))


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
    if root_bounds[lid].lb.shape[0] != 1:
        return "root bounds are not a single row"
    cone, stack = {lid}, [lid]
    while stack:
        for pred in net.preds.get(stack.pop(), []):
            if pred not in cone:
                cone.add(pred)
                stack.append(pred)
    nonlinear = sorted({_kind(net, other) for other in cone} - _PIECEWISE_LINEAR_KINDS)
    if nonlinear:
        return f"ancestor kinds {nonlinear} are not piecewise linear"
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


def _dense_interval(
    net: Net, lid: int, root_bounds: Mapping[int, Bounds], unstable: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Center and radius-weighted rows giving ``lb(z_a - z_b)`` by interval arithmetic.

    ``lb(z_a - z_b) = center[a] - center[b] - ||rows[a] - rows[b]||_1`` over the dense
    predecessor's input box; ``None`` when the predecessor is not a plain DENSE layer.
    """
    dense = net.preds[lid][0]
    layer = net.by_id[dense]
    if _kind(net, dense) != LayerKind.DENSE.value or layer.params.get("token_wise"):
        return None
    source = net.preds.get(dense, [])
    if len(source) != 1 or source[0] not in root_bounds:
        return None
    box = root_bounds[source[0]]
    lo, hi = box.lb.flatten(1)[0], box.ub.flatten(1)[0]
    if _kind(net, source[0]) == LayerKind.RELU.value:
        lo, hi = lo.clamp(min=0), hi.clamp(min=0)
    elif _kind(net, source[0]) not in (LayerKind.INPUT.value, LayerKind.INPUT_SPEC.value):
        return None
    weight = layer.params["weight"].to(lo)
    if weight.dim() != 2 or weight.shape[1] != lo.numel():
        return None
    bias = layer.params.get("bias")
    weight = weight.index_select(0, unstable)
    center = weight @ ((lo + hi) / 2)
    if isinstance(bias, torch.Tensor):
        center = center + bias.to(lo).index_select(0, unstable)
    return center, weight * ((hi - lo) / 2)


def _ranked_candidates(
    samples: torch.Tensor, interval: tuple[torch.Tensor, torch.Tensor] | None, cap: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Up to ``cap`` ordered pairs ``(a, b)`` of unstable positions, interval-proved first.

    A pair qualifies when ``z_a > z_b`` on every sample. Within each group pairs rank
    by their smallest sample gap. Returns the pairs ``[P, 2]``, a mask of those the
    interval already proves, and the number of sample-ordered pairs.
    """
    probe = samples[:_PROBE_SAMPLES]
    width = samples.shape[1]
    tile = max(1, _GAP_TILE_ELEMENTS // max(1, probe.shape[0] * width))
    screened = []
    for start in range(0, width, tile):
        rows = torch.arange(start, min(start + tile, width), device=samples.device)
        valid = (probe[:, rows, None] - probe[:, None, :]).amin(0) > 0
        if interval is not None:
            center, spread = interval
            lower = center[rows, None] - center[None, :] - torch.cdist(spread[rows], spread, p=1)
            assert not bool(((lower > certification_tolerance(lower)) & ~valid).any()), (
                "CLIMB invariant violated: a root sample contradicts an interval-proved relation"
            )
        first, second = torch.where(valid)
        screened.append(torch.stack((rows[first], second), dim=1))
    pairs = torch.cat(screened)
    chunk = max(1, _GAP_TILE_ELEMENTS // samples.shape[0])
    gap = torch.cat([
        (samples[:, part[:, 0]] - samples[:, part[:, 1]]).amin(0)
        for part in pairs.split(chunk)
    ]) if pairs.shape[0] else samples.new_empty(0)
    ordered = gap > 0
    pairs, gap = pairs[ordered], gap[ordered]
    proved = torch.zeros(pairs.shape[0], dtype=torch.bool, device=pairs.device)
    if interval is not None:
        center, spread = interval
        lower = (center[pairs[:, 0]] - center[pairs[:, 1]]
                 - (spread[pairs[:, 0]] - spread[pairs[:, 1]]).abs().sum(1))
        proved = lower > certification_tolerance(lower)
    # Larger than any sample gap, so interval-proved pairs outrank all others.
    priority = 2 * (samples.max() - samples.min()) + 1
    order = torch.topk(gap + priority * proved, min(cap, gap.numel())).indices
    return pairs[order], proved[order], int(ordered.sum())


def _difference_lower_bounds(
    net: Net, lid: int, root_bounds: dict[int, Bounds], pairs: torch.Tensor,
    width: int, dual_config: DualConfig,
) -> torch.Tensor:
    """``lb(z_i - z_j)`` from the root's backward pass on rows ``e_i - e_j``."""
    solver = DualSolver()
    lower = []
    for start in range(0, pairs.shape[0], _DIFFERENCE_ROWS_PER_CALL):
        chunk = pairs[start:start + _DIFFERENCE_ROWS_PER_CALL]
        rows = root_bounds[lid].lb.new_zeros((chunk.shape[0], width))
        index = torch.arange(chunk.shape[0], device=rows.device)
        rows[index, chunk[:, 0]] = 1.0
        rows[index, chunk[:, 1]] = -1.0
        result = solver._certify_refine_rows(
            net, root_bounds, rows, chunk.shape[0], net.preds[lid][0], _DIFFERENCE_ITERS,
            dual_config=dual_config,
        )
        lower.append(result.margins.detach())
    return torch.cat(lower)


def find_root_relations(
    net: Net, root_bounds: dict[int, Bounds], box: Bounds, *, cap: int, dual_config: DualConfig,
) -> RelationSearch:
    """Select candidate pairs per ReLU layer and keep those the root bound proves.

    Candidates are ordered pairs of root-unstable neurons that every root sample
    orders, capped per layer with interval-proved pairs first. The interval of the
    difference row proves a pair for free; the others are bounded by one backward
    pass on rows ``e_i - e_j``. A pair is kept when its lower bound exceeds the
    certification tolerance.
    """
    started = time.perf_counter()
    relu_ids = [layer.id for layer in net.layers
                if _kind(net, layer.id) == LayerKind.RELU.value and layer.id in root_bounds]
    skipped = {lid: reason for lid in relu_ids
               if (reason := _skip_reason(net, lid, root_bounds)) is not None}
    eligible = [lid for lid in relu_ids if lid not in skipped]
    samples = (sample_preactivations(net, box, eligible, root_inputs(box, ORDER_SAMPLES, 0))
               if eligible else {})
    skipped |= {lid: "no concrete activation module" for lid in eligible if lid not in samples}
    pairs: dict[int, torch.Tensor] = {}
    offsets: dict[int, int] = {}
    totals = dict.fromkeys(("unstable", "sample_ordered", "interval_pairs", "bounded_rows", "pairs"), 0)
    for lid in (lid for lid in eligible if lid not in skipped):
        lb, ub = root_bounds[lid].lb.flatten(1)[0], root_bounds[lid].ub.flatten(1)[0]
        unstable = torch.where((lb < 0) & (ub > 0))[0]
        totals["unstable"] += unstable.numel()
        if unstable.numel() < 2:
            continue
        local, proved, ordered = _ranked_candidates(
            samples[lid].to(lb).index_select(1, unstable),
            _dense_interval(net, lid, root_bounds, unstable), cap,
        )
        candidates, keep, bounded = unstable[local], proved.clone(), torch.where(~proved)[0]
        if bounded.numel():
            lower = _difference_lower_bounds(
                net, lid, root_bounds, candidates[bounded], lb.numel(), dual_config,
            )
            keep[bounded] = lower > certification_tolerance(lower)
        if bool(keep.any()):
            offsets[lid] = sum(value.shape[0] for value in pairs.values())
            pairs[lid] = candidates[keep]
        for key, count in zip(("sample_ordered", "interval_pairs", "bounded_rows", "pairs"),
                              (ordered, int(proved.sum()), bounded.numel(), int(keep.sum()))):
            totals[key] += count
        logger.info("CLIMB relations layer %d: %d unstable, %d sample-ordered, %d interval, "
                    "%d bounded, %d kept", lid, unstable.numel(), ordered, int(proved.sum()),
                    bounded.numel(), int(keep.sum()))
    for lid, reason in skipped.items():
        logger.info("CLIMB relations skip layer %d: %s", lid, reason)
    stats: dict[str, int | float] = {f"climb_relation_{key}": value for key, value in totals.items()}
    stats.update(climb_relation_layers=len(pairs), climb_relation_skipped_layers=len(skipped),
                 climb_relation_time_s=time.perf_counter() - started)
    term = RelationTerm(pairs, offsets, sum(value.shape[0] for value in pairs.values()))
    return RelationSearch(term, stats, skipped)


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
