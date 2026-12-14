"""Proof gate for scalar two-input ReLU lattices."""
from decimal import Decimal
import logging
from pathlib import Path
from time import monotonic

import torch

from act.back_end.solver.lattice import solve_lattice
from act.front_end.vnnlib_loader.lattice import lower_lattice
from vnncomp.witness_check import NUMBER, original_property
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def prove_lattice(onnx_path, spec_path, deadline):
    """Proof-only entry point, ignoring all proposed assignments."""
    return lattice_root(onnx_path, spec_path, deadline)[0]


def lattice_root(onnx_path, spec_path, deadline):
    """A structural or budget miss leaves the complete original query unresolved."""
    from google.protobuf.message import DecodeError

    try:
        spec, path = Path(spec_path), Path(onnx_path)
        if monotonic() >= deadline or spec.stat().st_size > 16384 or path.stat().st_size > 300 * 2**20:
            return False, None
        prop = original_property(spec.read_text(), ("X", "float32", (1, 2)), ("Y", "float32", (1, 1)))
        if len(prop.assertions) != 1:
            return False, None
        op, name, word = prop.assertions[0]
        if name != "Y_0" or op not in ("<=", ">=") or not isinstance(word, str) or not NUMBER.fullmatch(word):
            return False, None
        limit = Decimal(word)
        if any(abs(x.as_tuple().exponent) > 1000 for x in (*prop.lb, *prop.ub, limit)):
            return False, None
        graph = lower_lattice(path.read_bytes(), deadline)
        attempt("lattice_root", "recognition", "recognized", "two-input scalar lattice")
        count, point = solve_lattice(graph, prop.lb, prop.ub, op == ">=", limit, deadline)
        if point is not None and monotonic() < deadline:
            # The runner requires strict replay of this candidate on the
            # original ONNX graph and the complete VNNLIB property.
            candidate = torch.tensor([[float(x) for x in point]], dtype=torch.float32, device="cpu")
            return False, candidate
        log.info("[lattice] certified boxes and splits=%d", count)
        return count > 0, None
    except (ArithmeticError, DecodeError, ValueError, TypeError, IndexError, KeyError, StopIteration,
            OSError, RuntimeError) as exc:
        attempt("lattice_root", "adapter", "failed", type(exc).__name__)
        log.debug("[lattice] no certificate (%s)", exc)
        return False, None
