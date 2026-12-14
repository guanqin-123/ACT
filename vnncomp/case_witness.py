"""Own one result file and the input checks for a single VNN-COMP instance.

Proof-only routes can publish a token without loading the original graph.
Candidate filters are advisory. Only a validated, serialized assignment can
replace the initial unknown result with SAT.
"""
from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from vnncomp import run_evidence as evidence

if TYPE_CHECKING:
    import torch

    from vnncomp.witness_check import Decl

log = logging.getLogger("act.vnncomp.runner")


@contextmanager
def _draft(output, *, token=None):
    """A private sibling permits atomic promotion without clobbering other files."""
    draft = None
    try:
        with NamedTemporaryFile("w", dir=Path(output).parent, delete=False) as stream:
            draft = Path(stream.name)
            if token is not None:
                stream.write(token + "\n")
        yield draft
    finally:
        if draft is not None:
            draft.unlink(missing_ok=True)


def publish_token(path, token, *, deadline=None):
    """Leave the previous complete token in place even if the watchdog fires."""
    if token not in ("unknown", "unsat", "timeout"):
        raise ValueError("SAT requires a validated assignment")
    with _draft(path, token=token) as draft:
        if deadline is None or time.monotonic() < deadline:
            os.replace(draft, path)


def read_witness_box(spec, decls):
    """Pair the original predicate with its inward, witness-only input box."""
    from vnncomp.onnx_replay import representable_box
    from vnncomp.witness_check import original_property

    prop = original_property(Path(spec).read_text(), *decls)
    return prop, representable_box(prop)


def prepare_case_witness(
    onnx: str | Path,
    decls: tuple[Decl, Decl],
    x: torch.Tensor,
    input_dim: int,
    raw_forward: Callable[[torch.Tensor], torch.Tensor],
    *,
    original_model: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """Choose the input and evaluator for both export and serialized replay.

    IntegerInputCases.case_rows appends fixed subgraph values to each original
    input. The converted remainder consumes those values, while a VNN-LIB
    assignment carries only the original coordinates. Recompute the subgraph
    on the original ONNX every time, including after serialization.
    """
    shape = decls[0][2]
    width = math.prod(shape)
    if input_dim <= width:
        return x, raw_forward

    if tuple(x.shape) not in ((input_dim,), (1, input_dim)):
        raise ValueError(f"Expected one packed row of width {input_dim}, got {tuple(x.shape)}")

    if original_model is None:
        from vnncomp.onnx_replay import original_forward

        original_model = original_forward(onnx, decls)
    original = x.detach().reshape(-1)[:width].reshape(shape).cpu()
    return original, original_model


class WitnessReplay:
    """Share exact input endpoints and one CPU session within this instance."""

    def __init__(self, instance, decls, *, onnx, spec, output, deadline):
        self.onnx = onnx
        self.spec = Path(spec)
        self.decls = decls
        self.output = output
        self.deadline = deadline
        self.model = instance.raw_model
        self.input = instance.inputs[0].tensor if instance.inputs else None
        self.input_dim = int(self.input.numel()) if self.input is not None else 0
        self.param = next(self.model.parameters(), None)
        if self.param is None:
            self.param = next((b for b in self.model.buffers() if b.is_floating_point()), None)

    def raw_forward(self, x):
        """Match the converted model's shape, device and evaluation dtype."""
        import torch

        if self.input is not None and x.numel() == self.input_dim and x.shape != self.input.shape:
            x = x.reshape(self.input.shape)
        if self.param is not None:
            x = x.to(device=self.param.device, dtype=self.param.dtype)
        with torch.no_grad():
            return self.model(x)

    @cached_property
    def original_box(self):
        return read_witness_box(self.spec, self.decls)

    @cached_property
    def original_model(self):
        from vnncomp.onnx_replay import original_forward

        return original_forward(self.onnx, self.decls)

    def candidate_check(self, x: torch.Tensor) -> bool:
        """Reject discontinuous proposals early while the solver can keep searching."""
        from vnncomp.onnx_replay import adjust_candidate

        if time.monotonic() >= self.deadline:
            return False
        if self.decls is None or self.input_dim != math.prod(self.decls[0][2]):
            return True  # Packed and multi-input assignments require full export.
        try:
            prop, box = self.original_box
            feed = adjust_candidate(x.detach().cpu(), *box).reshape(self.decls[0][2])
        except ValueError:
            return False
        values = feed.flatten().tolist()
        width = math.prod(self.decls[1][2])
        for forward in (self.original_model, self.raw_forward):
            output = forward(feed).detach().flatten()[:width].tolist()
            if (len(output) != width or not all(map(math.isfinite, output))
                    or not prop.matches(values, output)):
                return False
        return time.monotonic() < self.deadline

    def _validate(self, draft: Path, x: torch.Tensor) -> bool:
        """Check the actual serialized inputs and the original ONNX outputs."""
        if self.decls is None:
            from vnncomp.dense_witness import write_dense_witness

            write_dense_witness(draft, self.onnx, self.spec, x, self.input_dim, self.raw_forward)
            log.info("[witness] valid=True dense multi-input")
            log.info("[onnx-replay] valid=True dense multi-input")
            return True

        from vnncomp.onnx_replay import adjust_candidate, exact_assignment
        from vnncomp.witness_check import check_witness

        prop, box = self.original_box
        original = self.original_model
        x, forward = prepare_case_witness(
            self.onnx, self.decls, x, self.input_dim, self.raw_forward, original_model=original,
        )
        x = adjust_candidate(x, *box)
        if len(prop.lb) == 2 and self.decls[1][1] == "real":
            from vnncomp.scalar_root import check_scalar_witness

            if not check_scalar_witness(self.onnx, prop, x):
                return False
        exact_assignment(draft, self.decls, x, original(x))
        valid, details = check_witness(draft, self.spec, *self.decls, forward, prop=prop)
        log.info("[witness] valid=%s %s", valid, details)
        if not valid:
            return False
        valid, details = check_witness(draft, self.spec, *self.decls, original,
                                       prop=prop, require_output_match=True)
        log.info("[onnx-replay] valid=%s %s", valid, details)
        return valid

    def publish(self, x: torch.Tensor, source: str | None = None) -> bool:
        """Publish a complete assignment atomically, after both checks and within budget."""
        if source:
            evidence.attempt(source, "candidate", "proposed")
        publish_token(self.output, "unknown")
        published = False
        try:
            with _draft(self.output) as draft:
                if (time.monotonic() < self.deadline and self._validate(draft, x)
                        and time.monotonic() < self.deadline):
                    os.replace(draft, self.output)
                    published = True
        # ONNX providers raise their own exception types. Any failed replay
        # rejects this proposal and leaves the proof obligation intact.
        except Exception as exc:  # noqa: BLE001
            log.info("[witness] valid=False %s: %s", type(exc).__name__, exc)
        if published:
            evidence.attempt("original_onnx", "witness", "valid")
        elif time.monotonic() >= self.deadline:
            evidence.attempt("original_onnx", "witness", "timeout", "deadline")
        else:
            evidence.attempt("original_onnx", "witness", "rejected", "candidate_rejected")
        return published

    def publish_first(self, candidates, source: str) -> bool:
        """A rejected draft excludes only one proposal, never an input region."""
        for x in candidates:
            if time.monotonic() >= self.deadline:
                break
            if self.publish(x, source):
                return True
        return False
