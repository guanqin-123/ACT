"""Exclude every unsafe output tail of a static arithmetic graph on a whole box."""
from __future__ import annotations

import logging
from math import isfinite
from pathlib import Path
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball
from act.back_end.solver.affine_graph import enclose
from act.front_end.vnnlib_loader.arithmetic_graph import read_arithmetic
from act.front_end.vnnlib_loader.vnnlib_parser import extract_vnnlib_2_io_decls
from vnncomp.box_formula import input_box, outward
from vnncomp.run_evidence import attempt
from vnncomp.witness_check import NUMBER, original_property

log = logging.getLogger(__name__)


def _query(spec, graph, device):
    decls = extract_vnnlib_2_io_decls(spec)
    if (decls is None or decls[0][1:] != ("float32", (1, graph.inputs))
            or decls[1][1:] != ("float32", (1, graph.outputs))):
        raise ValueError("arithmetic declarations do not match the graph")
    prop = original_property(Path(spec).read_text(), *decls)
    (term,) = prop.assertions
    clauses = term[1:] if term and term[0] == "or" else (term,)
    outputs = {f"Y_{i}": i for i in range(graph.outputs)}
    rows = []
    for test in clauses:
        if isinstance(test, tuple) and len(test) == 2 and test[0] == "and":
            test = test[1]
        if not isinstance(test, tuple) or len(test) != 3:
            raise ValueError("expected an output threshold")
        op, lhs, rhs = test
        if op not in (">=", "<="):
            raise ValueError("unsupported comparison")
        above = op == ">="
        if rhs in outputs:
            lhs, rhs, above = rhs, lhs, not above
        if lhs not in outputs or not isinstance(rhs, str) or not NUMBER.fullmatch(rhs):
            raise ValueError("expected an output and a numeric literal")
        # Widen the unsafe side: a lower threshold for >=, a higher one for <=.
        rows.append((outputs[lhs], above, outward(rhs, not above)))
    if not rows:
        raise ValueError("empty unsafe union")
    box = Ball.endpoints(*(torch.tensor(v, device=device, dtype=torch.float64)
                           for v in input_box(prop)))
    return box, rows


def prove_arithmetic(onnx_path, vnnlib_path, device, deadline):
    """Return false on any unsupported graph, unsupported query, or unexcluded tail."""
    import onnx
    from google.protobuf.message import DecodeError
    if not monotonic() < deadline:
        return False
    try:
        graph = read_arithmetic(onnx_path)
        box, rows = _query(vnnlib_path, graph, device)
        attempt("prove_arithmetic", "recognition", "recognized", "static arithmetic graph and output tails")
        bounds = enclose(graph, box, deadline)
        lo, hi = bounds.lo[0].cpu(), bounds.hi[0].cpu()
        for index, above, threshold in rows:
            edge = float((hi if above else lo)[index])
            log.info("[arithmetic] output=%d edge=%.10g threshold=%.10g", index, edge, threshold)
            if not isfinite(edge) or (edge >= threshold if above else edge <= threshold):
                return False
        return monotonic() < deadline
    except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError, OSError,
            DecodeError, onnx.checker.ValidationError, onnx.shape_inference.InferenceError) as exc:
        attempt("prove_arithmetic", "adapter", "failed", type(exc).__name__)
        log.info("[arithmetic] unavailable (%s)", exc)
        return False
