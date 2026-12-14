"""Select a child bound stage from completed waves, independently of the dual solver."""
from __future__ import annotations

from typing import Literal

from act.back_end.bab.child_bounds import ChildBounds

Stage = Literal["shared", "eta", "full"]
_MIN_ADAPTIVE_LANES = 16
_FULL_WAVES = 3


class ChildPolicy:
    """One query's schedule. Only committed child waves advance the counters."""

    def __init__(self, mode: Literal["full", "shared", "adaptive"]):
        self.mode = mode
        self.bounds = ChildBounds()
        self.stage: Stage = "shared" if mode != "full" else "full"
        self.full_left = 0
        self.lanes = dict(shared=0, eta=0, full=0)

    def select(self, lanes: int, *, has_root: bool, split: bool) -> Stage | None:
        if has_root or not split or not self.bounds.root:
            return None
        # Early weak splits multiply the entire frontier. Keep narrow waves precise.
        if self.mode == "adaptive" and lanes < _MIN_ADAPTIVE_LANES:
            return "full"
        return self.stage

    def observe(self, stage: Stage, lanes: int, closed: int) -> None:
        self.lanes[stage] += lanes
        if self.mode != "adaptive":
            return
        # Binary splitting grows the frontier when fewer than half close.
        if stage == "full":
            self.full_left -= 1
            if self.full_left <= 0:
                self.stage = "shared"
        elif 2 * closed >= lanes:
            self.stage = "shared"
        elif stage == "shared":
            self.stage = "eta"
        else:
            self.stage, self.full_left = "full", _FULL_WAVES

    def seed(self, state):
        if self.mode != "full":
            self.bounds.seed(state)

    # Existing experiment callers inspect or select slopes directly.
    @property
    def root(self):
        return self.bounds.root

    def slopes(self, rows, lanes):
        return self.bounds.slopes(rows, lanes)
