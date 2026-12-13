"""Query-local root slope cache and wave-level bound selection."""
import torch


class ChildPolicy:
    def __init__(self, mode):
        self.mode = mode
        self.root = {}
        self.stage = "shared" if mode != "full" else "full"
        self.full_left = 0
        self.lanes = dict(shared=0, eta=0, full=0)

    def seed(self, state):
        # ReLU tensors indexed by the original objective. Never share branches or eta.
        if self.mode != "full" and state and all(
            isinstance(t, torch.Tensor) and t.ndim in (2, 3) and t.shape[0] == 1
            for t in state.values()
        ):
            self.root = {lid: t.detach().clamp(0, 1) for lid, t in state.items()}

    def slopes(self, rows, lanes):
        result = {}
        for lid, t in self.root.items():
            if t.ndim == 2 or t.shape[1] == 1 or rows is None:
                result[lid] = t.expand(lanes, *t.shape[1:])
            elif rows.ndim == 1:
                result[lid] = t.index_select(1, rows).expand(lanes, -1, -1)
            else:
                result[lid] = t[0].index_select(0, rows.flatten()).reshape(lanes, rows.shape[1], -1)
        return result

    def observe(self, stage, lanes, closed):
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
            self.stage, self.full_left = "full", 3
