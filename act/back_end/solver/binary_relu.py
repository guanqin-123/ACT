"""Complete batched branch and bound for the binary ReLU encoding."""
from __future__ import annotations

import logging
import time

import torch

log = logging.getLogger(__name__)


@torch.no_grad()
def solve_binary(rows, device, deadline, *, max_batch=4096):
    """Return UNSAT only on exhaustion. A SAT candidate still requires replay.

    States contain -1 for a zero input, +1 for one, and 0 for a free input.
    All proof-relevant reductions are integer sums of at most 4096 terms of
    magnitude at most one, exactly representable in binary64. The heuristic
    score is used only to choose a split, never to eliminate a branch.
    """
    a = torch.as_tensor(rows, device=device, dtype=torch.float64)
    m, n = a.shape
    if not (0 < m <= 4096 and 0 < n <= 512 and max_batch > 0
            and ((a == -1) | (a == 0) | (a == 1)).all()):
        raise ValueError("unsupported clause matrix")
    incidence = a.abs()
    count = incidence.sum(1)
    stack = [a.new_zeros((1, n))]
    visited = 0
    while stack:
        if time.monotonic() >= deadline:
            return "unknown", None
        states = stack.pop()
        visited += len(states)
        matched = states @ a.T
        # A clause is impossible exactly when every participating input
        # already matches its forbidden sign. Remove only those subboxes.
        states_valid = (matched != count).all(dim=1)
        states, matched = states[states_valid], matched[states_valid]
        if not len(states):
            continue
        assigned = states.abs() @ incidence.T
        live = matched == assigned
        complete = (~live).all(1)
        if complete.any():
            x = states[complete][:1]
            log.info("[binary-root] candidate after %d nodes", visited)
            return "candidate", (x > 0).float()
        free = states == 0
        remaining = count - assigned
        # A live clause with one variable left requires its opposite sign.
        # Even contradictory unit clauses are safe here. One is enforced and
        # the other becomes a conflict on the next pass.
        force = -((live & (remaining == 1)).double() @ a).sign() * free
        forced = (force != 0).any(1)
        scores = (live * torch.exp2(-remaining)) @ incidence
        split = scores.masked_fill(~free, -1.).argmax(1, keepdim=True)
        first = (states + force).scatter(1, split, torch.where(
            forced[:, None], (states + force).gather(1, split), 1.))
        second = states[~forced].scatter(1, split[~forced], -1.)
        next_states = torch.cat((first, second))
        stack.extend(next_states.split(max_batch))
    log.info("[binary-root] exhausted all subboxes nodes=%d", visited)
    return "unsat", None
