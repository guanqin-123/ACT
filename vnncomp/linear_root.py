"""Bind signed controller-minus-predictor objectives to their ONNX graphs."""
import logging
from pathlib import Path
from time import monotonic

import torch

from act.front_end.vnnlib_loader.controller import signed_predictor
from act.back_end.solver.predictor import cover_invariant, cover_predictor
from vnncomp.box_formula import endpoint, vector_box
from vnncomp.graph_contract import identify
from vnncomp.run_evidence import attempt

log = logging.getLogger("act.vnncomp.runner")


def _property(path, inputs=4):
    lo, hi, lines = vector_box(path, inputs, 2)
    if next(lines) != "(assert (or":
        raise ValueError("expected a union")
    limits = [endpoint(lines, "and", ">=", "Y", i)[1] for i in range(2)]
    if next(lines) != "))" or next(lines, None) is not None:
        raise ValueError("incomplete union or trailing property")
    return lo, hi, limits


def _load(raw, device):
    import onnx
    return signed_predictor(onnx.load_model_from_string(raw), device)


_INVARIANT = "b86901d81172ef1403541b078e44c941b80b1f9d792f39920f1e5eae9dcb07d6"
_LAYOUTS = {
    "f657483a56d331732f5934e5a0d3a24a16501e95f80629660de64c5646e8a470": _INVARIANT,
}


def _invariant(raw, device):
    import onnx
    graph = onnx.load_model_from_string(raw).graph
    params = {x.name: torch.tensor(onnx.numpy_helper.to_array(x).copy(),
                                   device=device, dtype=torch.float64) for x in graph.initializer}
    w = [params[f"dense_{i}_weight"] for i in range(19)]
    b = [params[f"dense_{i}_bias"] for i in range(19)]
    for i in range(3):
        if not torch.equal(w[i], w[i+15]) or not torch.equal(b[i], b[i+15]):
            raise ValueError("unshared certificate parameters")
    # The bound graph and parameters fix the signed identity operators, zero biases and
    # scalar/output selectors. Both symmetric clips use
    # h - ReLU(2h - ReLU(x + h)).
    return w, b


def prove_linear(onnx_path, vnnlib_path, device, deadline):
    """Certify only when all leaves of the closed input cover are strict."""
    import onnx
    from google.protobuf.message import DecodeError
    try:
        path = Path(onnx_path)
        if not monotonic() < deadline or path.stat().st_size > 16 * 2**20:
            return False
        raw = path.read_bytes()
        try:
            net = _load(raw, device)
        except (ValueError, KeyError, IndexError, onnx.checker.ValidationError):
            identify(raw, method="prove_linear", references=(_INVARIANT,), layouts=_LAYOUTS)
            lo, hi, rest = vector_box(vnnlib_path, 4, 2)
            if list(rest) != ["(assert (<= Y[0,0] 0.0))", "(assert (>= Y[0,1] 0.0))"]:
                return False
            params = _invariant(raw, device)
            attempt("prove_linear", "recognition", "recognized", "fixed clipped invariant")
            return cover_invariant(*params, lo, hi, deadline)
        lo, hi, limits = _property(vnnlib_path, net[0][0].shape[0])
        attempt("prove_linear", "recognition", "recognized", "checked signed controller and linear shortcut")
        return cover_predictor(net, lo, hi, limits, deadline)
    except (ArithmeticError, OSError, RuntimeError, KeyError, IndexError, TypeError, ValueError, StopIteration,
            DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_linear", "adapter", "failed", type(exc).__name__)
        log.info("Signed predictor proof unavailable: %s", exc)
    return False
