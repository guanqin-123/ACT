"""Checked lowering of parallel ONNX towers to grouped normalized score bounds."""
from __future__ import annotations

import logging
import math
from time import monotonic
from pathlib import Path

import torch

from act.back_end.interval_arithmetic import Ball
from act.back_end.solver.normalized import grouped_scores, split_grouped_scores
from vnncomp.witness_check import NUMBER, original_property
from vnncomp.graph_contract import Coefficients, identify
from vnncomp.run_evidence import attempt
from vnncomp.box_formula import input_box, outward

log = logging.getLogger(__name__)

# All learned coefficients are consumed below. The grouping, normalization,
# score weights, gather indices and activations stay bound to the layout.
_CONV_PARALLEL = "888226c8eb25e6d90d4845830cc528dd3ffd08ae11af945666912479d53532fb"
_PARALLEL = "ddc8a92aab57ffcef09ff47ea112294bf2cfde7564f94855dd24f10e5af8f6ca"
_LAYOUTS = {
    "f05e7664809cf6f4fc6e109c437a6cfe2b936c0f10c87e681aa9831fe273651d": _CONV_PARALLEL,
    "4d238d3d0606ffd7ba4143d45977c021e3cee73c8c8ca9b1ae7a0e8e057a4906": _PARALLEL,
}


def _box(prop, device):
    lo, hi = (torch.tensor(v, device=device, dtype=torch.float64).reshape(2, 48)
              for v in input_box(prop))
    return Ball.endpoints(lo, hi)


def _convolution(kernel, bias, width):
    """Lower unit-stride 1D convolution in channel-major Flatten order."""
    channels, _, k = kernel.shape
    count = width - k + 1
    w = kernel.new_zeros((channels, count, width))
    for j in range(count):
        w[:, j, j:j+k] = kernel[:, 0]
    return w.flatten(0, 1), bias.repeat_interleave(count)


def _difference(data, box, required, deadline=math.inf):
    import onnx

    model = onnx.load_model_from_string(data)
    params = {t.name: torch.tensor(onnx.numpy_helper.to_array(t), device=box.device,
                                   dtype=torch.float64) for t in model.graph.initializer}
    def dense(i):
        return params[f"linear{i}.weight"], params[f"linear{i}.bias"]

    first = params["bw"], params["video_size"]
    if first[0].ndim == 3:
        full = _convolution(*first, 8)
        layers = [dense(0), dense(1), full, full, _convolution(*first, 6),
                  dense(2), dense(3), dense(4)]
    else:
        layers = [first] + [dense(i) for i in range(1, 8)]
    # Split the 12x8 input into two 6x8 batches. The last Gather reads
    # column 7 of row 4, and feeds Concat without the other groups' ReLU.
    groups = (([7], True), ([15], True), (slice(16, 24), True), (slice(24, 32), True),
              (slice(32, 38), True), ([39], False))
    weights = torch.tensor([[10.], [20.], [40.], [80.], [160.], [320.]],
                           device=box.device, dtype=torch.float64)
    scores = grouped_scores(box, groups, layers, weights)
    result = scores[0] - scores[1]
    for dimensions in (4, 5, 6):
        if monotonic() >= deadline:
            raise TimeoutError("normalized partition deadline")
        if float(result.lo) > required:
            break
        scores = split_grouped_scores(box, groups, layers, weights, dimensions=dimensions)
        result = scores[0] - scores[1]
        attempt("prove_normalized", "coverage", "complete", f"two groups of {1 << dimensions} boxes")
        log.info("[normalized-root] two complete covers of %d boxes each", 1 << dimensions)
    return result


def prove_normalized(onnx_path, spec_path, device, deadline=math.inf) -> bool:
    """A miss supplies no constraints to subsequent verification."""
    try:
        path = Path(onnx_path)
        if not monotonic() < deadline or not path.is_file() or path.stat().st_size > 4 * 2**20:
            return False
        data = path.read_bytes()
        identify(data, method="prove_normalized", references=(_PARALLEL, _CONV_PARALLEL),
                 layouts=_LAYOUTS, policy=Coefficients.LEARNED)
        prop = original_property(Path(spec_path).read_text(), ("X", "float32", (12, 8)),
                                 ("Y", "float32", (1, 1)))
        if len(prop.assertions) != 1 or prop.assertions[0][:2] != ("<=", "Y_0"):
            return False
        _, _, limit = prop.assertions[0]
        if not isinstance(limit, str) or not NUMBER.fullmatch(limit):
            return False
        threshold = outward(limit, True, adjacent=False)
        box = _box(prop, device)
        required = threshold + .01
        attempt("prove_normalized", "recognition", "recognized", "checked normalized score difference")
        result = _difference(data, box, required, deadline)
        lower, upper = float(result.lo), float(result.hi)
        log.info("[normalized-root] interval=[%.12g,%.12g] threshold=%.12g", lower, upper, threshold)
        # Also keep a guard on the normalization and final subtraction,
        # whose source graph uses float32 scores on a 10..320 scale.
        return (all(map(math.isfinite, (lower, upper, threshold)))
                and required < lower <= upper and monotonic() < deadline)
    except (ArithmeticError, OSError, TypeError, ValueError, RuntimeError, KeyError) as exc:
        attempt("prove_normalized", "adapter", "failed", type(exc).__name__)
        log.info("[normalized-root] no certificate (%s)", exc)
        return False
