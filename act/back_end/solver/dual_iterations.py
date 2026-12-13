# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from act.back_end.solver.solver_dual import DualResult
    from act.config.config import DualConfig

log = logging.getLogger(__name__)
StopReason = Literal["n_iters", "verified", "stagnation", "time", "fixed", "nonfinite"]
StopCriterion = Callable[[torch.Tensor], bool | torch.Tensor]
AdamGroup = tuple[list[torch.nn.Parameter], float]


class BestDualIterate:
    """Row-wise best evidence and the matching evaluated parameter values."""

    def __init__(
        self, bounds: torch.Tensor, tolerance: float, *, collect_primal: bool = False,
    ) -> None:
        self.bounds = bounds
        self.tolerance = tolerance
        self.forward: torch.Tensor | None = None
        self.sce: torch.Tensor | None = None
        self.collect_primal = collect_primal
        self.sce_sum: torch.Tensor | None = None
        self._by_row: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._by_lane: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._shared: list[tuple[torch.Tensor, torch.Tensor]] = []

    def track(self, saved: torch.Tensor, value: torch.Tensor, *, per_row: bool) -> None:
        """Register a buffer with its row, lane, or whole-batch update rule."""
        if per_row:
            self._by_row.append((saved, value))
        elif value.ndim and value.shape[0] == self.bounds.shape[0]:
            self._by_lane.append((saved, value))
        else:
            self._shared.append((saved, value))

    def combined(self) -> torch.Tensor:
        """Return the strongest available certified bound for each spec row."""
        backward = self.bounds.flatten()
        return backward if self.forward is None else torch.maximum(backward, self.forward)

    @torch.no_grad()
    def update(self, result: DualResult) -> tuple[torch.Tensor, torch.Tensor]:
        """Save evidence before Adam mutates its parameters; return device stop flags."""
        assert result.dual_margins is not None
        detached = result.dual_margins.detach().view_as(self.bounds)
        finite = torch.isfinite(detached)
        improved = finite & (detached > self.bounds)
        gained = (finite & (detached > self.bounds + self.tolerance)).any()
        self.bounds.copy_(torch.where(improved, detached, self.bounds))

        for mask, pairs in ((improved, self._by_row), (improved.any(1), self._by_lane)):
            for saved, value in pairs:
                choose = mask.reshape(*mask.shape, *((1,) * (value.ndim - mask.ndim)))
                saved.copy_(torch.where(choose, value, saved))
        if self._shared:
            any_improved = improved.any()
            for saved, value in self._shared:
                saved.copy_(torch.where(any_improved, value, saved))

        if result.forward_margins is not None:
            if self.forward is None:
                self.forward = result.forward_margins.detach().clone()
            else:
                torch.maximum(self.forward, result.forward_margins, out=self.forward)
        if result.sce is not None:
            # The first evaluation always runs eagerly. In-place additions
            # to that buffer are replayed by the graph, once per iteration.
            if self.collect_primal:
                if self.sce_sum is None:
                    self.sce_sum = result.sce.detach().clone()
                else:
                    self.sce_sum.add_(result.sce)
            if self.sce is None:
                self.sce = result.sce.detach().clone()
            else:
                mask = improved.flatten().reshape(-1, *((1,) * (self.sce.ndim - 1)))
                self.sce.copy_(torch.where(mask, result.sce, self.sce))
        return gained, finite.all()


@dataclass(frozen=True, slots=True)
class _CapturedIteration:
    graph: torch.cuda.CUDAGraph
    flags: tuple[torch.Tensor, torch.Tensor]

    def replay(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Run bound evaluation, best-state merge, and Adam into static buffers."""
        self.graph.replay()
        return self.flags


def run_dual_iterations(
    *,
    evaluate: Callable[[], DualResult],
    best: BestDualIterate,
    policy: DualConfig,
    n_iters: int,
    alpha_group: AdamGroup,
    eta_group: AdamGroup,
    lr_decay: float,
    refresh_forward: bool,
    expired: Callable[[], bool],
    stop_criterion: StopCriterion | None,
) -> tuple[int, StopReason]:
    """Run the same evaluate/merge/step sequence eagerly or with fixed-bound replay."""
    device = best.bounds.device
    graph_requested = policy.cuda_graph
    fallback = None
    if device.type != "cuda":
        fallback = "the objective is not on CUDA"
    elif refresh_forward:
        fallback = "intermediate bounds are refreshed"
    elif n_iters < 2:
        fallback = "not enough iterations after warmup"
    elif torch.is_anomaly_enabled():
        fallback = "autograd anomaly detection is enabled"
    elif graph_requested and torch.cuda.is_current_stream_capturing():
        fallback = "the caller is already capturing"
    use_graph = graph_requested and fallback is None
    if graph_requested and fallback is not None:
        log.debug("CUDA graph unavailable; using eager dual iterations: %s", fallback)

    groups = []
    rates: list[torch.Tensor] = []
    for params, rate in (alpha_group, eta_group):
        if params:
            lr: torch.Tensor | float = rate
            if use_graph:
                # Fused CUDA Adam reads its tensor learning rate as float32.
                lr = torch.tensor(rate, device=device, dtype=torch.float32)
                rates.append(lr)
            groups.append({"params": params, "lr": lr})
    optimizer = torch.optim.Adam(groups, capturable=use_graph, fused=True if use_graph else None)
    scheduler = (
        torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=lr_decay)
        if not use_graph and lr_decay < 1.0 else None
    )

    def step(result: DualResult) -> None:
        """Differentiate and project the current iterate; advance the next step's rate."""
        assert result.dual_margins is not None
        (-result.dual_margins.sum()).backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        elif lr_decay < 1.0:
            for rate in rates:
                rate.mul_(lr_decay)
        with torch.no_grad():
            for value in alpha_group[0]:
                value.clamp_(0.0, 1.0)
            for value in eta_group[0]:
                value.clamp_(min=0)

    def capture(stream: torch.cuda.Stream) -> _CapturedIteration | None:
        """Record after warmup, without taking a step until the first replay."""
        optimizer.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                result = evaluate()
                flags = best.update(result)
                step(result)
        except RuntimeError as error:
            # Errors unrelated to capture must still reach the caller.
            message = str(error).lower()
            if not any(text in message for text in ("captur", "cuda graph", "out of memory")):
                raise
            log.debug("CUDA graph capture failed; using eager dual iterations: %s", error)
            return None
        return _CapturedIteration(graph, flags)

    flat_iterations = 0

    @torch.no_grad()
    def stop(flags: tuple[torch.Tensor, torch.Tensor], differentiable: bool) -> StopReason | None:
        """Read the certification, stagnation, and finiteness flags together."""
        nonlocal flat_iterations
        checked = list(flags)
        if stop_criterion is not None:
            certified = stop_criterion(best.combined())
            checked.append(torch.as_tensor(certified, device=device, dtype=torch.bool))
        gained, finite, *certified = torch.stack(checked).tolist()
        flat_iterations = 0 if gained else flat_iterations + 1
        if certified and certified[0]:
            return "verified"
        if 0 < policy.stagnation_patience <= flat_iterations:
            return "stagnation"
        if expired():
            return "time"
        if not differentiable:
            return "fixed"
        if not finite:
            return "nonfinite"
        return None

    with torch.enable_grad():
        first = 1
        captured = None
        if use_graph:
            current = torch.cuda.current_stream(device)
            side = torch.cuda.Stream(device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                warm = evaluate()
                assert warm.dual_margins is not None
                reason = stop(best.update(warm), warm.dual_margins.requires_grad)
                if reason is None:
                    step(warm)
            current.wait_stream(side)
            if reason is not None:
                return first, reason
            del warm
            first += 1
            captured = capture(side)
        for iteration in range(first, n_iters + 1):
            if captured is not None:
                # On early exit the replay's extra step is unobservable: only
                # the already-saved pre-step evidence is returned.
                reason = stop(captured.replay(), True)
                if reason is not None:
                    return iteration, reason
            else:
                optimizer.zero_grad(set_to_none=True)
                result = evaluate()
                assert result.dual_margins is not None
                reason = stop(best.update(result), result.dual_margins.requires_grad)
                if reason is not None:
                    return iteration, reason
                step(result)
    return n_iters, "n_iters"
