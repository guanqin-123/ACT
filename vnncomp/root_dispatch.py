"""Ordered, lazy root methods for the single-instance runner.

Each option owns its methods and their precedence. Only an explicit complete
proof may terminate with UNSAT. A proposed input must go through the runner's
original-model replay, even if a method also performs its own feasibility check.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from time import monotonic
from typing import Any, Callable


class State(Enum):
    CONTINUE = "continue"
    PROVED = "proved"
    CANDIDATE = "candidate"
    UNKNOWN = "unknown"
    EXPIRED = "expired"


@dataclass(frozen=True)
class RootResult:
    state: State
    candidate: Any = None

    def __post_init__(self):
        if (self.state is State.CANDIDATE) != (self.candidate is not None):
            raise ValueError("Only a candidate result can carry a witness proposal")


def interpret(value, outcome: str) -> RootResult:
    """Check legacy adapter responses before either attribution or publication."""
    if outcome == "candidate":
        return RootResult(State.CONTINUE) if value is None else RootResult(State.CANDIDATE, value)
    if outcome == "status":
        if value is None:
            return RootResult(State.CONTINUE)
        if type(value) is str and value in ("unsat", "unknown"):
            # A recognized vision graph without its independent proof must stop.
            return RootResult(State.PROVED if value == "unsat" else State.UNKNOWN)
    if outcome == "proof" and type(value) is bool:
        return RootResult(State.PROVED if value else State.CONTINUE)
    if outcome in ("status_candidate", "proof_candidate") and isinstance(value, tuple) and len(value) == 2:
        status, candidate = value
        if outcome == "proof_candidate" and type(status) is bool:
            if not status and candidate is not None:
                return RootResult(State.CANDIDATE, candidate)
            if candidate is None:
                return interpret(status, "proof")
        if outcome == "status_candidate" and type(status) is str:
            if status == "candidate" and candidate is not None:
                return RootResult(State.CANDIDATE, candidate)
            if candidate is None and status in ("unsat", "unknown"):
                return interpret(status == "unsat", "proof")
    raise ValueError(f"Invalid root response for {outcome}")


@dataclass(frozen=True)
class Request:
    model: str
    spec: str
    device: str
    deadline: float
    on_candidate: Callable | None = None


def _standard(q):
    return (q.model, q.spec, q.device, q.deadline), {}


def _cpu(q):
    return (q.model, q.spec, q.deadline), {}


def _power(q):
    return (q.model, q.spec, q.deadline), {"device": q.device}


def _paired(q):
    return (q.model, q.spec, q.device, q.deadline), {"on_candidate": q.on_candidate}


@dataclass(frozen=True)
class Method:
    module: str
    function: str
    outcome: str = "proof"
    arguments: Callable = _standard

    def run(self, request: Request, observe: Callable) -> RootResult:
        fn = getattr(import_module(f"vnncomp.{self.module}_root"), self.function)
        values, options = self.arguments(request)
        return observe(fn, *values, outcome=self.outcome, until=request.deadline, **options)


@dataclass(frozen=True)
class Route:
    flag: str
    description: str
    methods: tuple[Method, ...]


# Keep the historical priority, including asymmetric proof/candidate ordering.
ROUTES = (
    Route("scalar-root", "exclude polynomial clauses using an exact scalar output range", (
        Method("scalar", "prove_scalar", arguments=_cpu),
        Method("scalar", "braking_candidate", "candidate", _cpu))),
    Route("linear-root", "bound both signed controller errors over an input partition", (
        Method("linear", "prove_linear"),)),
    Route("power-root", "bound arithmetic graphs or power-flow limits on a complete input box", (
        Method("power", "power_candidate", "candidate"),
        Method("arithmetic", "prove_arithmetic"),
        Method("power", "prove_power", arguments=_power))),
    Route("lyapunov-root", "use checked phase and quadratic bounds for supported Lyapunov queries", (
        Method("lyapunov", "try_lyapunov_root", "status"),
        Method("lyapunov", "lyapunov_candidate", "candidate"))),
    Route("binary-root", "use exact binary propagation for recognized two-layer ReLU constraints", (
        Method("binary", "binary_root", "status_candidate"),)),
    Route("hinge-root", "bound a binary one-hidden-layer ReLU margin by a concave minorant", (
        Method("hinge", "prove_hinge"),)),
    Route("dense-cover", "verify dense ReLU classifiers or unions of boxes and output thresholds", (
        Method("split", "solve_classifier", "proof_candidate"),
        Method("dense", "prove_dense_boxes"))),
    Route("generator-cover", "enclose a scalar attention generator on a complete input partition", (
        Method("generator", "prove_generator"),)),
    Route("coordinate-root", "bound a dense output or a conjunction of pairwise comparisons", (
        Method("paired", "prove_coordinate"), Method("advisory", "prove_advisory"))),
    Route("paired-root", "prove shared-input equivalence with paired affine propagation", (
        Method("paired", "prove_paired", arguments=_paired),)),
    Route("lattice-root", "propagate exact rational comparisons through recognized min/max networks", (
        Method("lattice", "lattice_root", "proof_candidate", _cpu),)),
    Route("affine-boxes", "verify scalar CNN properties by affine propagation on closed input boxes", (
        Method("scalar_cnn", "prove_scalar_cnn"),)),
    Route("normalized-root", "use checked affine propagation for supported normalized outputs", (
        Method("normalized", "prove_normalized"), Method("cardinality", "prove_cardinality"))),
)

# A candidate from an earlier route must still pass the vision certificate gate.
VISION = Route("vision-root", "use certificate-gated root checks on supported ViT layouts and sparse VGG16 boxes",
               (Method("vision", "try_vision_root", "status"),))


def dispatch(args, deadline, observe, routes=ROUTES) -> RootResult:
    """Try enabled methods in order, stopping before any work after expiry."""
    request = Request(args.onnx, args.vnnlib, args.device, deadline, getattr(args, "paired_candidate", None))
    for route in routes:
        if not getattr(args, route.flag.replace("-", "_"), False):
            continue
        for method in route.methods:
            if not monotonic() < deadline:
                return RootResult(State.EXPIRED)
            result = method.run(request, observe)
            if result.state is not State.CONTINUE:
                return result
    return RootResult(State.CONTINUE)
