"""Strict property gate for complete binary ReLU branch and bound."""
from __future__ import annotations

from decimal import Decimal
import logging
from pathlib import Path

from act.back_end.solver.binary_relu import solve_binary
from act.front_end.vnnlib_loader.binary_relu import binary_rows
from vnncomp.witness_check import original_property
from vnncomp.run_evidence import attempt


def binary_root(model, spec, device, deadline):
    import onnx
    from google.protobuf.message import DecodeError

    try:
        rows = binary_rows(model)
        prop = original_property(Path(spec).read_text(), ("X", "float32", (1, rows.shape[1])),
                                 ("Y", "float32", (1, 2)))
        if (not all(v == 0 for v in prop.lb) or not all(v == 1 for v in prop.ub)
                or len(prop.assertions) != 2):
            return "unknown", None
        left, right = prop.assertions
        if not (len(left) == len(right) == 3 and left[:2] == (">=", "Y_0")
                and right[:2] == ("<=", "Y_1") and Decimal(left[2]) == 1 and Decimal(right[2]) == 0):
            return "unknown", None
        attempt("binary_root", "recognition", "recognized", "binary ReLU rows and unit box")
        return solve_binary(rows, device, deadline)
    except (ArithmeticError, ValueError, TypeError, RuntimeError, KeyError, OSError,
            onnx.checker.ValidationError, DecodeError, IndexError) as exc:
        attempt("binary_root", "adapter", "failed", type(exc).__name__)
        logging.getLogger(__name__).info("[binary-root] unavailable (%s)", exc)
        return "unknown", None
