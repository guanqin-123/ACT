"""Read conjunctive output comparisons for an ACAS-style dense network."""
import logging
import math
from pathlib import Path
from time import monotonic

import numpy as np

from act.back_end.solver.advisory_cover import certify_advisory
from act.front_end.vnnlib_loader.paired import read_dense_network
from vnncomp.witness_check import original_property
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def _query(path):
    prop = original_property(Path(path).read_text(), ("X", "float32", (1,1,1,5)),
                             ("Y", "float32", (1,5)))
    def endpoint(value, sign):
        x = float(value)
        if not math.isfinite(x) or abs(x) > 10000:
            raise ValueError("invalid input bound")
        outer = min if sign < 0 else max
        return outer(math.nextafter(x, sign), float(np.float32(x)))

    lower = tuple(endpoint(x, -math.inf) for x in prop.lb)
    upper = tuple(endpoint(x, math.inf) for x in prop.ub)
    outputs = {f"Y_{i}": i for i in range(5)}
    comparisons = []
    for term in prop.assertions:
        if not isinstance(term, tuple) or len(term) != 3:
            raise ValueError("expected a plain output inequality")
        op, left, right = term
        if op not in ("<=", ">=") or left not in outputs or right not in outputs:
            raise ValueError("expected a pair of output scores")
        i, j = outputs[left], outputs[right]
        comparisons.append((j, i) if op == "<=" else (i, j))
    if not comparisons or any(a > b for a, b in zip(lower,upper)):
        raise ValueError("empty comparison or input box")
    return lower, upper, comparisons


def prove_advisory(onnx_path, spec_path, device, deadline):
    if not monotonic() < deadline:
        return False
    try:
        net = read_dense_network(onnx_path)
        query = _query(spec_path)
        attempt("prove_advisory", "recognition", "recognized", "dense conjunction of score comparisons")
        return certify_advisory(net, *query, device, deadline)
    except Exception as exc:
        attempt("prove_advisory", "adapter", "failed", type(exc).__name__)
        log.info("[advisory] no certificate (%s: %s)", type(exc).__name__, exc)
        return False
