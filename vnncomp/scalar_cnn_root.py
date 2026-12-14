"""Recognize a sequential scalar property before running the affine verifier."""
import logging
from time import monotonic
from google.protobuf.message import DecodeError

from act.back_end.solver.affine_boxes import excludes
from act.front_end.vnnlib_loader.scalar_cnn import load_scalar_cnn
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def prove_scalar_cnn(model_path, spec_path, device, deadline):
    if monotonic() >= deadline:
        return False
    try:
        query = load_scalar_cnn(model_path, spec_path, device)
        attempt("prove_scalar_cnn", "recognition", "recognized", "scalar CNN and affine boxes")
        return excludes(*query, deadline)
    except (DecodeError, ValueError, IndexError, OSError, RuntimeError, ArithmeticError, TypeError, KeyError) as exc:
        attempt("prove_scalar_cnn", "adapter", "failed", type(exc).__name__)
        log.info('[affine-boxes] no certificate (%s)', exc)
        return False
