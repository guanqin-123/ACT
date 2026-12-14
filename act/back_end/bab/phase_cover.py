"""Exhaustive binary ReLU phase search for one scalar objective.

The bound callback owns the numerical proof for each complete decision path.
The search owns the frontier and may return a lower bound only after all
leaves close. Cached multipliers are optional starting points for children.
"""
from collections import deque
from collections.abc import Callable
import logging
from time import monotonic

import torch


Path = tuple[tuple[int, int, int], ...]
Choice = tuple[int, int] | None
Evaluate = Callable[[list[Path]], tuple[torch.Tensor, list[Choice]]]
log = logging.getLogger(__name__)


def cover_phases(evaluate: Evaluate, threshold, band, deadline: float, *,
                 max_nodes: int, on_split: Callable[[Path, int], None] | None = None,
                 batch_size: int = 16, max_depth: int = 30):
    """Prove a strict lower threshold, or report no certificate and the work done."""
    if batch_size < 1:
        raise ValueError("phase batch size must be positive")
    pending: deque[Path] = deque([()])
    minimum = None
    visited = pruned = 0
    while pending and visited < max_nodes:
        if not monotonic() < deadline:
            raise TimeoutError("phase cover deadline")
        size = min(batch_size, len(pending), max_nodes - visited)
        paths = [pending.popleft() for _ in range(size)]
        visited += size
        best, choices = evaluate(paths)
        # A missing child must never be silently broadcast to an entire wave.
        if best.shape != (size,) or len(choices) != size:
            return None, visited
        slack = best - threshold
        unresolved = ~(slack.isfinite() & (slack > band))
        if unresolved.shape != (size,):
            return None, visited
        low = best.masked_fill(unresolved, torch.inf).min()
        minimum = low if minimum is None else torch.minimum(minimum, low)
        open_lanes = torch.where(unresolved)[0].tolist()
        pruned += size - len(open_lanes)
        if log.isEnabledFor(logging.INFO) and (
                visited == max_nodes or visited == size or visited // 256 != (visited - size) // 256):
            log.info("phase cover visited=%d pruned=%d depth=%d last_batch_min=%.8g",
                     visited, pruned, len(paths[0]), float(slack.min()))
        for lane in open_lanes:
            path, choice = paths[lane], choices[lane]
            if choice is None or len(path) >= max_depth:
                return None, visited
            lid, index = choice
            if on_split is not None:
                on_split(path, lane)
            pending.extend(path + ((lid, index, sign),) for sign in (-1, 1))
    if not monotonic() < deadline:
        raise TimeoutError("phase cover deadline")
    complete = not pending and minimum is not None and minimum.isfinite()
    return (minimum if complete else None), visited
