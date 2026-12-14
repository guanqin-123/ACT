"""Bind signed controller-minus-predictor objectives to their ONNX graphs."""
from hashlib import sha256
import logging
from pathlib import Path

import torch

from act.back_end.solver.predictor import cover_invariant, cover_predictor
from vnncomp.box_formula import endpoint, vector_box
from vnncomp.run_evidence import attempt

log = logging.getLogger("act.vnncomp.runner")
# The Gemm/ReLU chain, input slice, concatenation order and final signed
# difference are checked against the exact ONNX bytes used to extract weights.
_MODELS = {
    "fedc1ccaa66d31dcac3d5bffe51dbca60f82104935d56ff18ce8d491434dc6d2",
    "fa90404bd205ef2a5ccd87dd6975a7a1f0fe4cc8f7f9b98cc986b935c9405d6a",
    "d6061308ebba99bb7a83c7511b3103deaa4694f207b29528c0325087703fbc3e",
    "92509bffe210a7c76657fa107a81d250caf46ff2a84c59097c69cbd0a60fdf62",
    "09f2c47796462f3f60ec2f34cb1bdae3bd6b44f7d6eb851015fd873c718f719c",
    "c3f9a98f4e6c44c103568669318cda7c9fadbfa3a157965fdeda78a47811aa05",
    "aa7039d339ce807b11f263a5043115e4ed5a82a22eea7507bf2a405c80da1f10",
    "64339fcca47b22e93833641e22e7b3816a18da5c35110e51a6f703d1bacbaedf",
    "2b209536ae14e3b38953a3e8359423b62fbd79e23d52faf835110e4cedbaf13f",
    "9d0dfa8e77db9a3ad5c76a932dcf06253e182b85e7ca4afe7131528ddf2fba67",
}


def _property(path):
    lo, hi, lines = vector_box(path, 4, 2)
    if next(lines) != "(assert (or":
        raise ValueError("expected a union")
    limits = [endpoint(lines, "and", ">=", "Y", i)[1] for i in range(2)]
    if next(lines) != "))" or next(lines, None) is not None:
        raise ValueError("incomplete union or trailing property")
    return lo, hi, limits


def _load(raw, device):
    if sha256(raw).hexdigest() not in _MODELS:
        raise ValueError("unrecognized controller")
    import onnx

    graph = onnx.load_model_from_string(raw).graph
    state = {w.name: torch.tensor(onnx.numpy_helper.to_array(w).copy(),
                                  dtype=torch.float64, device=device) for w in graph.initializer}
    weights = [state[f"main.{i}.weight"].T.contiguous() for i in range(0, 16, 2)]
    bias = [state[f"main.{i}.bias"] for i in range(0, 16, 2)]
    head = state["onnx::MatMul_47"].T
    shortcut = state["onnx::MatMul_48"].T
    if not torch.equal(state["onnx::MatMul_49"], head.new_tensor([[1., -1.], [-1., 1.]])):
        raise ValueError("unsupported signed difference")
    signed = torch.cat((head, -head))
    skip = torch.cat((head.new_zeros((2, 2)), torch.cat((-shortcut, shortcut))), dim=1)
    return weights, bias, [w.abs() for w in weights], signed, skip


_INVARIANT = "b86901d81172ef1403541b078e44c941b80b1f9d792f39920f1e5eae9dcb07d6"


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
    # The pinned bytes fix the signed identity operators, zero biases and
    # scalar/output selectors. Both symmetric clips use
    # h - ReLU(2h - ReLU(x + h)).
    return w, b


def prove_linear(onnx_path, vnnlib_path, device, deadline):
    """Certify only when all leaves of the closed input cover are strict."""
    try:
        raw = Path(onnx_path).read_bytes()
        if sha256(raw).hexdigest() == _INVARIANT:
            lo, hi, rest = vector_box(vnnlib_path, 4, 2)
            if list(rest) != ["(assert (<= Y[0,0] 0.0))", "(assert (>= Y[0,1] 0.0))"]:
                return False
            params = _invariant(raw, device)
            attempt("prove_linear", "recognition", "recognized", "fixed clipped invariant")
            return cover_invariant(*params, lo, hi, deadline)
        lo, hi, limits = _property(vnnlib_path)
        net = _load(raw, device)
        attempt("prove_linear", "recognition", "recognized", "fixed signed predictor")
        return cover_predictor(net, lo, hi, limits, deadline)
    except (OSError, RuntimeError, KeyError, IndexError, TypeError, ValueError, StopIteration) as exc:
        attempt("prove_linear", "adapter", "failed", type(exc).__name__)
        log.info("Signed predictor proof unavailable: %s", exc)
    return False
