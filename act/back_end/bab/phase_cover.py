"""Exhaustive binary ReLU phase search for one scalar objective.

The bound callback owns the numerical proof for each complete decision path.
The search owns the frontier and may return a lower bound only after all
leaves close. Cached multipliers are optional starting points for children.
"""
import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic

import torch

Path = tuple[tuple[int, int, int], ...]
Choice = tuple[int, int] | None
log = logging.getLogger(__name__)


@dataclass
class PhaseChoices:
    """Keep discrete split decisions on device until lane closure is known."""

    layers: list[int]
    layer: torch.Tensor
    neuron: torch.Tensor
    split: torch.Tensor

    def __len__(self):
        return len(self.layer)

    def collect(self, unresolved=None) -> list[tuple[int, Choice]]:
        if unresolved is None:
            unresolved = torch.ones_like(self.split)
        packed = torch.stack((self.layer, self.neuron, self.split, unresolved), 1)
        return [(lane, (self.layers[k], i) if split else None)
                for lane, (k, i, split, active) in enumerate(packed.tolist()) if active]


Evaluate = Callable[[list[Path]], tuple[torch.Tensor, list[Choice] | PhaseChoices]]


@dataclass
class PhaseSearch:
    """One search budget and a separate queue of untrusted input vertices.

    The affine box minimizer can violate its own phase assumptions. The
    checker evaluates the original property and never removes a proof path.
    """

    max_nodes: int
    max_depth: int
    check: Callable[[torch.Tensor], torch.Tensor | None] | None = None
    visited: int = 0
    witness: torch.Tensor | None = None
    _vertices: list[torch.Tensor] = field(default_factory=list)
    _size: int = 0

    def propose(self, vertices: torch.Tensor) -> None:
        self._vertices.append(vertices)
        self._size += len(vertices)

    def flush(self, deadline: float, *, force: bool = False) -> None:
        # Combine many waves on-device before invoking the concrete model.
        if not self._vertices or (not force and self._size < 128):
            return
        vertices = torch.cat(self._vertices)
        self._vertices.clear()
        self._size = 0
        if self.check is not None and monotonic() < deadline:
            self.witness = self.check(vertices)


def piece_vertices(net, bounds, vertices, rows):
    """Reconstruct the candidate model lazily on the first open objective."""
    from act.back_end.solver.primal_recovery import affine_piece_vertices
    from act.util.counterexample import get_concrete_model

    model = get_concrete_model(net, bounds.lb).eval().model
    return affine_piece_vertices(model, bounds, vertices, rows)


@torch.no_grad()
def check_root_vertices(net, bounds, vertices, rows, phase_search, deadline):
    """Check affine support proposals without feeding any values back to the proof."""
    phase_search.propose(vertices)
    try:
        phase_search.propose(piece_vertices(net, bounds, vertices, rows))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        # A model without a differentiable reconstruction can still
        # validate the unmodified root vertices and use proof replay.
        log.debug("Skipping local affine vertices: %s", exc)
    phase_search.flush(deadline, force=True)


class PhaseHints:
    """Store only feasible starting prices for open parents of one objective.

    Certificates, signs and pruning decisions never come from this cache.
    Each child reconstructs its own complete PhaseBatch and replays support.
    """
    def __init__(self, residuals):
        self.ids = {lid: torch.where(v > 0)[0] for lid, v in residuals.items()}
        self.parents = {}
        self.last = None

    @torch.no_grad()
    def capture(self, slopes, prices):
        def pack(state):
            return torch.cat([state[k].index_select(1, ids) for k, ids in self.ids.items()], 1)
        self.last = torch.stack((pack(slopes), pack(prices)), 1)

    def remember(self, path, lane):
        self.parents[path] = self.last[lane]

    @torch.no_grad()
    def restore(self, paths, slopes, prices):
        if not paths[0]:
            return
        # The two children are queued consecutively. An odd final batch is
        # possible only at the node cap, where a partial cover is discarded.
        parents = [path[:-1] for path in paths]
        packed = torch.stack([self.parents[path] for path in parents])
        for path in set(parents):
            del self.parents[path]
        packed.nan_to_num_(nan=0., posinf=1., neginf=0.).clamp_(0., 1.)
        start = 0
        for lid, ids in self.ids.items():
            end = start + len(ids)
            slopes[lid].index_copy_(1, ids, packed[:, 0, start:end])
            prices[lid].index_copy_(1, ids, packed[:, 1, start:end])
            start = end


def cover_objective(optimize, output, row, threshold, band, deadline, *,
                    max_nodes, residuals=None, search: PhaseSearch | None = None):
    """Schedule complete phase waves for one row with optional parent prices."""
    rates = tuple(.22 * .83**step for step in range(24))
    hints = PhaseHints(residuals) if residuals is not None else None
    child_rates = (.12, .09, .065, .045, .03, .02, .012, .006)
    on_input = search.propose if search is not None and search.check is not None else None

    def evaluate(paths):
        rows = row.expand(len(paths), -1)
        if hints is None and on_input is None:
            return optimize(output, rows, deadline, rates, paths=paths)
        trial_rates = child_rates if hints is not None and paths[0] else rates
        return optimize(output, rows, deadline, trial_rates, paths=paths,
                        hints=hints, on_input=on_input, defer_choices=True)

    result = cover_phases(evaluate, threshold, band, deadline, max_nodes=max_nodes,
                          on_split=hints.remember if hints is not None else None, search=search)
    if search is not None:
        search.flush(deadline, force=True)
    return result


def cover_phases(evaluate: Evaluate, threshold, band, deadline: float, *,
                 max_nodes: int, on_split: Callable[[Path, int], None] | None = None,
                 batch_size: int = 16, max_depth: int | None = None,
                 search: PhaseSearch | None = None):
    """Prove a strict lower threshold, or report no certificate and the work done."""
    if batch_size < 1:
        raise ValueError("phase batch size must be positive")
    pending: deque[Path] = deque([()])
    if search is not None:
        max_nodes = min(max_nodes, search.max_nodes - search.visited)
        max_depth = search.max_depth if max_depth is None else min(max_depth, search.max_depth)
    minimum = None
    visited = pruned = 0
    while pending and visited < max_nodes:
        if not monotonic() < deadline:
            raise TimeoutError("phase cover deadline")
        size = min(batch_size, len(pending), max_nodes - visited)
        paths = [pending.popleft() for _ in range(size)]
        visited += size
        best, choices = evaluate(paths)
        if search is not None:
            search.visited += size
        # A missing child must never be silently broadcast to an entire wave.
        if best.shape != (size,) or len(choices) != size:
            return None, visited
        slack = best - threshold
        unresolved = ~(slack.isfinite() & (slack > band))
        if unresolved.shape != (size,):
            return None, visited
        low = best.masked_fill(unresolved, torch.inf).min()
        minimum = low if minimum is None else torch.minimum(minimum, low)
        if isinstance(choices, PhaseChoices):
            open_lanes = choices.collect(unresolved)
        else:
            open_lanes = [(i, choices[i]) for i, active in enumerate(unresolved.tolist()) if active]
        pruned += size - len(open_lanes)
        checkpoint = visited == max_nodes or visited == size or visited // 256 != (visited - size) // 256
        if search is not None:
            # Empty the tail at the existing progress checkpoints. On wide
            # waves each proposal can represent substantial GPU work.
            search.flush(deadline, force=checkpoint)
            if search.witness is not None:
                return None, visited
        if checkpoint and log.isEnabledFor(logging.INFO):
            log.info("phase cover visited=%d pruned=%d depth=%d last_batch_min=%.8g",
                     visited, pruned, len(paths[0]), float(slack.min()))
        for lane, choice in open_lanes:
            path = paths[lane]
            if choice is None or (max_depth is not None and len(path) >= max_depth):
                return None, visited
            lid, index = choice
            if on_split is not None:
                on_split(path, lane)
            pending.extend(path + ((lid, index, sign),) for sign in (-1, 1))
    if not monotonic() < deadline:
        raise TimeoutError("phase cover deadline")
    complete = not pending and minimum is not None and minimum.isfinite()
    return (minimum if complete else None), visited
