"""Optional complete proof for a pair of isomorphic, shared-input networks."""
from __future__ import annotations

import logging
import time

from act.back_end.solver.paired_zonotope import certify_pair, paired_candidate
from act.front_end.vnnlib_loader.paired import read_pair, read_query
from act.front_end.vnnlib_loader.vnnlib_parser import VNNLibParseError
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def prove_paired(encoded_onnx, vnnlib_path, device, deadline, *, on_candidate=None) -> bool:
    """Return True only after all directions have been excluded before the deadline."""
    import onnx
    from google.protobuf.message import DecodeError

    try:
        if not time.monotonic() < deadline:
            return False
        query = read_query(vnnlib_path)
        networks = read_pair(encoded_onnx)
        attempt("prove_paired", "recognition", "recognized", "two dense networks with shared input")
        if on_candidate is not None:
            candidate = paired_candidate(networks, query, device, min(deadline, time.monotonic()+2.))
            if candidate is not None and time.monotonic() < deadline:
                attempt("prove_paired", "candidate", "proposed", "paired_candidate")
                on_candidate(candidate)
                return False
        return certify_pair(networks, query, device, deadline) and time.monotonic() < deadline
    except (ArithmeticError, OSError, TypeError, ValueError, RuntimeError, LookupError,
            VNNLibParseError, DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_paired", "adapter", "failed", type(exc).__name__)
        log.info("[paired-root] no certificate (%s)", exc)
        return False



def prove_coordinate(onnx_path, spec_path, device, deadline):
    """Recognize a single unsafe Y_i >= t assertion on the checked dense graph."""
    import math
    from decimal import Decimal
    from pathlib import Path
    from google.protobuf.message import DecodeError
    import onnx
    import numpy as np
    from act.back_end.solver.paired_zonotope import certify_coordinate
    from act.front_end.vnnlib_loader.paired import PairedQuery, read_dense_network
    from vnncomp.witness_check import original_property, NUMBER

    def endpoint(exact, direction):
        x = float(exact)
        if not math.isfinite(x) or abs(x) > 10000:
            raise ValueError("invalid endpoint")
        outer = min if direction < 0 else max
        return outer(math.nextafter(x, direction), float(np.float32(x)))

    try:
        prop = original_property(Path(spec_path).read_text(), ("X", "float32", (1, 1, 1, 5)),
                                 ("Y", "float32", (1, 5)))
        (term,) = prop.assertions
        if not isinstance(term, tuple) or len(term) != 3:
            return False
        op, out, threshold = term
        if (op != ">=" or out not in {f"Y_{n}" for n in range(5)}
                or not isinstance(threshold, str) or not NUMBER.fullmatch(threshold)):
            return False
        safe = math.nextafter(endpoint(Decimal(threshold), -math.inf), -math.inf)
        if not safe < Decimal(threshold):
            return False
        query = PairedQuery(tuple(endpoint(x, -math.inf) for x in prop.lb),
                            tuple(endpoint(x, math.inf) for x in prop.ub), safe)
        network = read_dense_network(onnx_path)
        attempt("prove_coordinate", "recognition", "recognized", "dense network and one output threshold")
        return certify_coordinate(network, query, int(out[2:]), device, deadline)
    except (ArithmeticError, OSError, TypeError, ValueError, RuntimeError, LookupError,
            DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_coordinate", "adapter", "failed", type(exc).__name__)
        log.info("[coordinate-root] no certificate (%s)", exc)
        return False
