"""Read conjunctive output comparisons for a centered dense ReLU network."""
import logging
from pathlib import Path
from time import monotonic

from act.back_end.solver.advisory_cover import certify_advisory
from act.front_end.vnnlib_loader.paired import declared_widths, read_dense_network
from vnncomp.box_formula import input_box
from vnncomp.witness_check import original_property
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def _query(path, network=None):
    text = Path(path).read_text()
    inputs, count = declared_widths(text) if network is None else (network.inputs, network.outputs)
    prop = original_property(text, ("X", "float32", (1, 1, 1, inputs)),
                             ("Y", "float32", (1, count)))
    lower, upper = input_box(prop, limit=10000)
    outputs = {f"Y_{i}": i for i in range(count)}
    comparisons = []
    for term in prop.assertions:
        if not isinstance(term, tuple) or len(term) != 3:
            raise ValueError("expected a plain output inequality")
        op, left, right = term
        if op not in ("<=", ">=") or left not in outputs or right not in outputs:
            raise ValueError("expected a pair of output scores")
        i, j = outputs[left], outputs[right]
        comparisons.append((j, i) if op == "<=" else (i, j))
    if not comparisons:
        raise ValueError("missing output comparison")
    return lower, upper, comparisons


def prove_advisory(onnx_path, spec_path, device, deadline):
    if not monotonic() < deadline:
        return False
    try:
        net = read_dense_network(onnx_path)
        query = _query(spec_path, net)
        attempt("prove_advisory", "recognition", "recognized", "dense conjunction of score comparisons")
        return certify_advisory(net, *query, device, deadline)
    except Exception as exc:
        attempt("prove_advisory", "adapter", "failed", type(exc).__name__)
        log.info("[advisory] no certificate (%s: %s)", type(exc).__name__, exc)
        return False
