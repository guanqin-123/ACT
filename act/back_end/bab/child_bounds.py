"""Turn a wave's chosen stage into dual solver settings and per-lane slopes."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from act.config.config import BaBConfig, DualConfig

if TYPE_CHECKING:
    from act.back_end.bab.child_policy import Stage

_ETA_STEPS = 2


class ChildBounds:
    def __init__(self):
        self.root: dict[int, torch.Tensor] = {}

    def seed(self, state):
        # Cache only ReLU slopes by original objective. Never share phases or eta.
        if state and all(isinstance(t, torch.Tensor) and t.ndim in (2, 3) and t.shape[0] == 1
                         for t in state.values()):
            self.root = {lid: t.detach().clamp(0, 1) for lid, t in state.items()}

    def slopes(self, rows: torch.Tensor | None, lanes: int) -> dict[int, torch.Tensor]:
        result = {}
        for lid, t in self.root.items():
            if t.ndim == 2 or t.shape[1] == 1 or rows is None:
                result[lid] = t.expand(lanes, *t.shape[1:])
            elif rows.ndim == 1:
                result[lid] = t.index_select(1, rows).expand(lanes, -1, -1)
            else:
                result[lid] = t[0].index_select(0, rows.flatten()).reshape(lanes, rows.shape[1], -1)
        return result

    def settings(self, stage: Stage | None, config: BaBConfig, dual: DualConfig,
                 rows: torch.Tensor | None, lanes: int) -> tuple[BaBConfig, dict | None]:
        if stage == "shared":
            return config, self.slopes(rows, lanes)
        if stage == "eta":
            steps = min(_ETA_STEPS, config.child_n_iters or dual.n_iters)
            return replace(config, eta_only_children=True, child_n_iters=steps), None
        return config, None
