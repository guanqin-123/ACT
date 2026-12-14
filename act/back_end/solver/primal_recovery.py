# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.
"""Verification-only candidate generation for a single affine/ReLU property.

Each dual iteration minimizes a linear form over the input box. Its optimizer
is often a corner on the wrong side of a split. Average these primal inputs
for each output row, then solve a one-dimensional restriction of the network
along the segment from the best iterate's input to the average. Neither the
average nor this restricted LP supplies any evidence for pruning.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable

import torch
from torch import nn

from act.back_end.core import Bounds, Net
from act.front_end.specs import InKind
from act.pipeline.verification.act2torch import ActGraphModule
from act.util.counterexample import get_concrete_model, validate_counterexamples

# In particular, no MaxPool or products of variable operands.
_AFFINE_RELU = frozenset("""
    INPUT INPUT_SPEC ASSERT DENSE CONV1D CONV2D CONV3D CONVTRANSPOSE2D
    BN SCALE BIAS CONSTANT RELU ADD SUB AVGPOOL1D AVGPOOL2D AVGPOOL3D
    ADAPTIVEAVGPOOL2D RESHAPE FLATTEN TRANSPOSE CONCAT
""".split())


def box_vertices(lo: torch.Tensor, hi: torch.Tensor, *, limit: int = 64) -> torch.Tensor | None:
    """Enumerate the distinct extrema of linear objectives over a small input box.

    A nonlinear network can attain a more extreme value in the interior.
    A miss therefore supplies no lower bound or pruning information.
    """
    if lo.ndim != 1 or lo.shape != hi.shape or not bool((lo <= hi).all()):
        raise ValueError("expected a nonempty flat input box")
    free = torch.where(lo != hi)[0]
    if (1 << len(free)) > limit:
        return None
    rows = torch.arange(1 << len(free), device=lo.device)
    bits = torch.arange(len(free), device=lo.device)
    high = ((rows[:, None] >> bits) & 1).bool()
    result = lo.expand(len(rows), -1).clone()
    result[:, free] = torch.where(high, hi[free], lo[free])
    return result


@torch.no_grad()
def affine_piece_vertices(model, bounds: Bounds, vertices: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Minimize the local affine objective over nested sets of box vertices.

    On a fixed ReLU piece, changing at most k coordinates is a linear
    selection problem. Take the k largest decreases. A new vertex may leave
    that piece, so it is only a proposal for the original concrete checker.
    """
    lo, hi = bounds.lb, bounds.ub
    x = vertices.to(lo).reshape(-1, *lo.shape[1:])
    # The root emits every objective in the same order at each trial.
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        output = model(x).flatten(1)
        scores = (output.view(-1, len(rows), output.size(1)) * rows.to(output)).sum(2).flatten()
        selected = scores.detach().topk(min(2, len(scores)), largest=False).indices
        coeff, = torch.autograd.grad(scores.index_select(0, selected).sum(), x)
    coeff = coeff.index_select(0, selected).flatten(1)
    current = x.index_select(0, selected).flatten(1)
    vertex = torch.where(coeff > 0., lo.flatten(1), hi.flatten(1))
    gains = coeff * (current - vertex)
    width = gains.size(1)
    order = gains.argsort(1, descending=True)
    ranks = torch.empty_like(order).scatter_(1, order, torch.arange(width, device=x.device).expand_as(order))
    sizes = 1 << torch.arange(0, width.bit_length(), 2, device=x.device)
    partial = torch.where(ranks < sizes[:, None, None], vertex, current)
    return torch.cat((vertex, partial.flatten(0, 1)))


def supports_recovery(net: Net, input_shape: tuple[int, ...]) -> bool:
    """BaB can combine lanes from one property; never mix batched properties."""
    if not input_shape or any(layer.kind not in _AFFINE_RELU for layer in net.layers):
        return False
    specs = [layer.params for layer in net.layers if layer.kind == "INPUT_SPEC"]
    targets = [layer.params for layer in net.layers if layer.kind == "ASSERT"]
    return (
        len(specs) == len(targets) == 1
        and specs[0]["kind"] in (InKind.BOX, InKind.LINF_BALL)
        and all(isinstance(specs[0].get(k), torch.Tensor)
                and specs[0][k].numel() == math.prod(input_shape) for k in ("lb", "ub"))
        and targets[0]["thresholds"].numel() == targets[0]["M"]
    )


class _FixedPhase(nn.Module):
    """Propagate two endpoints through the same midpoint ReLU pattern."""

    def __init__(self, intervals: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        super().__init__()
        self.intervals = intervals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        start, end = x.chunk(2)
        active = (start + end) >= 0
        # A neuron stays in the chosen phase if (1-t)*a + t*b >= 0.
        # t=1/2 satisfies every such inequality by construction.
        a = torch.where(active, start, -start)
        b = torch.where(active, end, -end)
        crossing = a / (a - b)
        lo = torch.where(a < 0, crossing, 0.).flatten(1).amax(1)
        hi = torch.where(b < 0, crossing, 1.).flatten(1).amin(1)
        self.intervals.append((lo, hi))
        return torch.cat((torch.where(active, start, 0.), torch.where(active, end, 0.)))


def replace_relus(graph: ActGraphModule, factory: Callable[[], nn.Module]) -> ActGraphModule:
    """Give candidate search fresh gates without mutating the concrete checker."""
    restricted = copy.copy(graph)
    restricted._modules = graph._modules.copy()
    restricted.layers = nn.ModuleDict({
        key: factory() if isinstance(layer, nn.ReLU) else layer
        for key, layer in graph.layers.items()
    })
    return restricted


def phase_endpoints(
    graph: ActGraphModule, first: torch.Tensor, second: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect every ReLU phase on the line, checking both LP extremes.

    Any affine objective reaches an optimum at one of the two ends. The
    graph clone owns the temporary ReLU modules while sharing read-only
    weights. The concrete checker must never execute a fixed ReLU pattern.
    """
    intervals: list[tuple[torch.Tensor, torch.Tensor]] = []
    restricted = replace_relus(graph, lambda: _FixedPhase(intervals))
    restricted(torch.cat((first, second)))
    if not intervals:
        return first, second
    shape = (-1,) + (1,) * (first.ndim - 1)
    lo = torch.stack([i[0] for i in intervals]).amax(0).reshape(shape)
    hi = torch.stack([i[1] for i in intervals]).amin(0).reshape(shape)
    return torch.lerp(first, second, lo), torch.lerp(first, second, hi)


@torch.no_grad()
def recover_candidate(
    net: Net, box: Bounds, extrema: torch.Tensor, extrema_sum: torch.Tensor | None,
    iterations: int, slack: torch.Tensor, unresolved: torch.Tensor,
) -> tuple[int, torch.Tensor] | None:
    """Check up to eight promising lane/row pairs in one concrete replay.

    A hit only needs to satisfy the original property and original input
    constraints. It need not satisfy a node's ReLU splits. A miss cannot
    be used as a node verdict, including when every phase is fixed.
    """
    scores = slack.masked_fill(~unresolved[:, None], torch.inf).flatten()
    rows = scores.topk(min(8, scores.numel()), largest=False).indices
    lanes = rows // slack.shape[1]
    first = extrema.index_select(0, rows)
    low = box.lb.index_select(0, lanes).reshape_as(first)
    high = box.ub.index_select(0, lanes).reshape_as(first)
    center = torch.lerp(low, high, .5)
    if extrema_sum is not None and iterations > 1:
        average = extrema_sum.reshape_as(extrema).index_select(0, rows) / iterations
        distinct = (average != first).flatten(1).any(1)
        second = torch.where(distinct.reshape(-1, *((1,) * (first.ndim - 1))), average, center)
        second = second.clamp(low, high)
    else:
        second = center

    model = get_concrete_model(net, first).eval()
    graph = getattr(model, "model", None)
    proposals = [first, second]
    if isinstance(graph, ActGraphModule):
        proposals.extend(phase_endpoints(graph, first, second))
    candidates = torch.cat(proposals)
    valid = validate_counterexamples(net, candidates, tolerance=0.0)
    valid &= unresolved[lanes].repeat(len(proposals))
    hits = torch.where(valid)[0]
    if not hits.numel():
        return None
    row = hits[0]
    return int(lanes[row % lanes.numel()]), candidates[row].clone()
