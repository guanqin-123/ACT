# ===- Batched PGD counterexample search ---------------------------------====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# ===----------------------------------------------------------------------====#

"""Batched projected gradient ascent over box-constrained properties."""

from dataclasses import dataclass
import time

import torch

from act.front_end.specs import InKind, OutKind
from act.front_end.verifiable_model import VerifiableModel
from act.pipeline.verification.instance import convert_model
from act.util.counterexample import output_violations, validate_counterexamples
from act.util.device_manager import get_default_device


@dataclass(frozen=True, slots=True)
class PGDOptions:
    """Gradient updates and uniform restarts, in addition to the centre start."""

    steps: int
    restarts: int


@torch.enable_grad()
def batched_pgd(
    wrapped: VerifiableModel, options: PGDOptions, deadline: float,
) -> torch.Tensor | None:
    """Find a validated witness before the monotonic deadline, if possible."""
    box = wrapped.input_spec.spec
    device = get_default_device()
    if device.type != "cuda" or box.kind not in (InKind.BOX, InKind.LINF_BALL):
        return None

    wrapped.to(device).eval()
    lb, ub = box.lb.to(device), box.ub.to(device)
    if torch.equal(lb, ub):
        return None

    lanes = lb.shape[0]
    lane = torch.arange(lanes, device=device)
    rows = lane.repeat(options.restarts + 1)
    width = ub - lb
    alpha = width.reshape(lanes, -1).amax(dim=1).reshape(-1, *([1] * (lb.ndim - 1))) / 8
    offsets = torch.rand((options.restarts, *lb.shape), device=device, dtype=lb.dtype)
    x = lb + torch.cat((torch.full_like(lb.unsqueeze(0), 0.5), offsets)) * width
    x = x.clamp(min=lb, max=ub)
    spec = wrapped.output_spec.spec
    net = None
    competitors = true_labels = None
    momentum = torch.zeros_like(x)

    for step in range(options.steps + 1):
        if time.monotonic() >= deadline:
            break
        batch = x.flatten(0, 1).detach().requires_grad_()
        # The spec layers make host-side decisions; score their margins directly.
        outputs = wrapped.model(wrapped.input_layer(batch))
        with torch.no_grad():
            violated, margin = output_violations(outputs.detach(), spec, rows=rows)
            if bool(violated.any()):
                # Select one restart per lane without changing the ASSERT alignment.
                best = margin.masked_fill(~violated, -torch.inf).reshape(-1, lanes).argmax(0)
                candidates = x[best, lane]
                if net is None:
                    net = convert_model(wrapped)
                valid = validate_counterexamples(net, candidates)
                if bool(valid.any()):
                    return candidates.index_select(0, valid.to(torch.int64).argmax().reshape(1))
            if step == 0 and options.restarts and spec.kind == OutKind.TOP1_ROBUST:
                logits = outputs.detach().reshape(options.restarts + 1, lanes, -1)
                true_labels = spec._gather_rows(
                    lane, lanes, device, outputs.dtype, {"y_true": 0}
                )["y_true"].reshape(-1, 1).long()
                # Different restarts pursue different disjuncts instead of all
                # following the same runner-up. The centre keeps the full margin.
                centre = logits[0].scatter(1, true_labels, -torch.inf)
                count = min(options.restarts, centre.shape[1] - 1)
                ranked = centre.topk(count, dim=1).indices.T
                competitors = ranked[torch.arange(options.restarts, device=device) % count]
        if step == options.steps or time.monotonic() >= deadline or not outputs.requires_grad:
            break
        if competitors is None:
            objective = spec.severity(outputs, rows=rows).sum()
        else:
            logits = outputs.reshape(options.restarts + 1, lanes, -1)
            centre_margin = spec.severity(logits[0], rows=lane)
            directed = (logits[1:].gather(2, competitors.unsqueeze(-1))
                        - logits[1:].gather(2, true_labels.expand(options.restarts, -1, -1)))
            objective = centre_margin.sum() + directed.sum()
        grad, = torch.autograd.grad(objective, batch, allow_unused=True)
        if grad is None:
            break
        momentum.mul_(0.9).add_(grad.reshape_as(x), alpha=0.1)
        x = (x + alpha * momentum.sign()).clamp(min=lb, max=ub)
        alpha = alpha * 0.99
    return None
