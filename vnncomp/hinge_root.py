"""Bind a two-score inequality to a validated single-hidden-layer network."""
import logging
from pathlib import Path
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball
from act.back_end.solver.hinge_cover import certify_margin
from act.front_end.vnnlib_loader.dense_chain import read_dense
from vnncomp.box_formula import input_box
from vnncomp.witness_check import original_property
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def prove_hinge(model, spec, device, deadline):
    import onnx
    from google.protobuf.message import DecodeError
    if not monotonic() < deadline:
        return False
    try:
        chain = read_dense(model, device)
        if len(chain.layers) != 2 or chain.inputs > 256 or chain.outputs != 2:
            return False
        (w, b), (v, bias) = chain.layers
        prop = original_property(Path(spec).read_text(), ("X", "float32", (1, chain.inputs)),
                                 ("Y", "float32", (1, 2)))
        (expr,) = prop.assertions
        if expr in (("<=", "Y_0", "Y_1"), (">=", "Y_1", "Y_0")):
            keep = 0
        elif expr in (("<=", "Y_1", "Y_0"), (">=", "Y_0", "Y_1")):
            keep = 1
        else:
            return False
        lo, hi = (torch.tensor(row, dtype=torch.float64, device=device) for row in input_box(prop))
        attempt("prove_hinge", "recognition", "recognized", "single hidden ReLU layer and score comparison")
        return certify_margin(Ball.endpoints(lo, hi), (w.T, b, v.T, bias), keep, 1 - keep, deadline)
    except (ArithmeticError, TypeError, ValueError, LookupError, RuntimeError, OSError,
            DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_hinge", "adapter", "failed", type(exc).__name__)
        log.info("[hinge-cover] no certificate (%s)", exc)
        return False
