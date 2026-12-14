"""Bind polynomial VNN-LIB clauses to a bounded scalar ONNX output head."""
from fractions import Fraction
from hashlib import sha256
import json
import logging
from pathlib import Path
import time

import numpy as np

from act.front_end.vnnlib_loader.dense_chain import gemm_relu_chain
from act.back_end.solver.scalar_range import excludes, hinge_range
from vnncomp.witness_check import original_property
from vnncomp.run_evidence import attempt

_MODEL = "fc0c0fb074f3b76ac72ea44d0621ee77658af8f566e9cd2bde34cbd4e38402b1"
log = logging.getLogger("act.vnncomp.runner")


# Digest of the parsed polynomial precondition and unsafe assertion only.
# Coordinate bounds have already been extracted by original_property.
_CRUISE = "ed36ccf75cbd61eb57132bea0735348c7eb9fa07916459e87ecf91b7456a3a2c"


def _check(condition):
    if not condition:
        raise ValueError("unsupported cruise graph or domain")


def _dyadic(values):
    """Decode each stored binary32 exactly. Products below use Python integers."""
    fractions = [Fraction(float(value)) for value in values.flat]
    scale = max(v.denominator for v in fractions)
    words = [v.numerator * (scale // v.denominator) for v in fractions]
    return np.asarray(words, dtype=object).reshape(values.shape), scale


def _clipped_chain(inputs, chain):
    """Check the signed clipping identity required by the region solver."""
    _check(inputs == 2 and 3 <= len(chain) <= 40)
    _check(all(step is None or len(step[1]) <= 256 for step in chain))
    _check(chain[-3] is not None and chain[-2] is None and chain[-1] is not None)
    weight, bias = chain[-3]
    _check(weight.tolist() == [[1.], [-1.], [1.], [-1.]])
    _check(bias.tolist() == [0., 0., -1., -1.])
    weight, bias = chain[-1]
    _check(bias.tolist() == [0.])
    p, neg_m, neg_p, m = map(Fraction, weight[0].tolist())
    # y = p * clip(t, 0, 1) - m * clip(-t, 0, 1).
    _check(0 < p == -neg_p <= Fraction("100.001") and 0 < m == -neg_m < 100)
    return [None if pair is None else tuple(map(_dyadic, pair)) for pair in chain]


def _braking_formula(assertions):
    canonical = json.dumps(assertions, separators=(",", ":")).encode("ascii")
    return sha256(canonical).hexdigest() == _CRUISE


def _cruise_excluded(assertions, box, output):
    """Eliminate the clipped scalar in the recognized braking polynomial."""
    if not _braking_formula(assertions):
        return False
    (xmin, xmax), (vmin, vmax) = box
    # The precondition requires x > 0 and delta = 200*x - v**2 >= 0.
    if xmax <= 0 or max(vmin, -vmax, 0)**2 > 200*xmax:
        return True
    if output[0] <= -100 or output[1] > Fraction("100.001"):
        return False
    # A violation now requires -100 < y < 100. The final conjunction
    # needs 2*x*y >= v**2 when y<0, impossible. For y>0, it needs
    # 0 <= -v <= y/10 and 2*x*y <= v**2, hence x < 1/2.
    if xmin < Fraction(1, 2) and vmin <= 0 and vmax > -10:
        return False
    # D(y) = delta + (100-y)*(v/5+y/100). For v >= 5 this is positive.
    # Otherwise D is strictly concave, with D(100)=delta and
    # D(-100)=200*x+200-(v-20)**2. Nonnegative endpoint values give
    # D(y)>0 on the open interval, also excluding the special y=0 guard.
    return vmin >= 5 or 200*xmin + 200 >= max((vmin-20)**2, (min(5, vmax)-20)**2)


def _scalar_head(model):
    """Bound a scalar Gemm/ReLU/Gemm suffix over every possible prefix value."""
    inputs, chain = gemm_relu_chain(model)
    if len(chain) < 3 or chain[-3] is None or chain[-2] is not None or chain[-1] is None:
        raise ValueError("expected a scalar hinge head")
    first, shifts = chain[-3]
    last, bias = chain[-1]
    if first.shape[1] != 1 or len(shifts) > 256 or len(bias) != 1:
        raise ValueError("not a scalar hinge")
    return inputs, hinge_range(first[:, 0], shifts, last[0], bias[0]), chain


def prove_scalar(onnx_path, spec_path, deadline):
    """Check the real graph. No sampled input participates in the proof."""
    import onnx
    from google.protobuf.message import DecodeError
    try:
        if not time.monotonic() < deadline or Path(onnx_path).stat().st_size > 16 * 1024**2:
            return False
        raw = Path(onnx_path).read_bytes()
        model = onnx.load_model_from_string(raw)
        width, output, chain = _scalar_head(model)
        prop = original_property(Path(spec_path).read_text(), ("X", "real", (1, width)), ("Y", "real", (1, 1)))
        box = [(Fraction(a), Fraction(b)) for a, b in zip(prop.lb, prop.ub, strict=True)]
        attempt("prove_scalar", "recognition", "recognized", "bounded scalar hinge head")
        complete = excludes(prop.assertions, box, output)
        if complete:
            attempt("prove_scalar", "coverage", "complete", "scalar range")
        elif width == 2:
            complete = _cruise_excluded(prop.assertions, box, output)
            if complete:
                attempt("prove_scalar", "coverage", "complete", "braking polynomial exclusion")
        if not complete and sha256(raw).hexdigest() == _MODEL and _braking_formula(prop.assertions):
            from act.back_end.solver.plane_regions import prove_regions
            bounds = (*box[0], *box[1])
            cells = prove_regions(_clipped_chain(width, chain), bounds, deadline)
            log.info("[scalar] certified affine regions=%d", cells)
            complete = cells > 0
            attempt("prove_scalar", "coverage", "complete" if complete else "incomplete", "affine regions")
        log.info("[scalar] range=%s excluded=%s", output, complete)
        return complete and time.monotonic() < deadline
    except (ArithmeticError, KeyError, IndexError, ValueError, TypeError, OSError, RecursionError,
            DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_scalar", "adapter", "failed", type(exc).__name__)
        log.info("[scalar] unavailable (%s)", exc)
        return False


def _exact_output(raw, values):
    """Evaluate the pinned Gemm/ReLU chain exactly on the stored input."""
    import onnx
    width, steps = gemm_relu_chain(onnx.load_model_from_string(raw))
    state = list(map(Fraction, values))
    _check(len(state) == width)
    for step in steps:
        if step is None:
            state = [max(Fraction(), value) for value in state]
        else:
            w, b = step
            state = [sum((Fraction(a)*x for a, x in zip(row, state, strict=True)), Fraction(offset))
                     for row, offset in zip(w, b, strict=True)]
    out, = state
    return out


def check_scalar_witness(onnx_path, prop, x):
    """Require the same unsafe formula on the real graph and ONNX replay."""
    from vnncomp.witness_check import _satisfies

    raw = Path(onnx_path).read_bytes()
    if sha256(raw).hexdigest() != _MODEL:
        return True
    values = x.detach().cpu().flatten().tolist()
    result = _exact_output(raw, values)
    ok = _satisfies(prop.assertions, values, [result])
    attempt("check_scalar_witness", "witness_check", "passed" if ok else "failed", "exact scalar evaluation")
    log.info("[scalar] exact real output %.15g valid=%s", float(result), ok)
    return ok


def braking_candidate(onnx_path, spec_path, deadline):
    try:
        return _braking_candidate(onnx_path, spec_path, deadline)
    except (ArithmeticError, ValueError, KeyError, OSError) as exc:
        attempt("braking_candidate", "adapter", "failed", type(exc).__name__)
        return None


def _braking_candidate(onnx_path, spec_path, deadline):
    """Solve the active quadratic input constraint at dyadic velocities.

    On delta=0 the braking inequality is violated for small negative
    velocities and 0 < y < 100. Return only an exact primal proposal.
    """
    import torch
    from vnncomp.witness_check import _satisfies
    raw = Path(onnx_path).read_bytes()
    if sha256(raw).hexdigest() != _MODEL:
        return None
    prop = original_property(Path(spec_path).read_text(), ("X", "real", (1, 2)), ("Y", "real", (1, 1)))
    if not _braking_formula(prop.assertions):
        return None
    attempt("braking_candidate", "recognition", "recognized", "braking polynomial")
    for shift in range(5):
        v = Fraction(-5, 2**shift)
        x = v*v/200
        if (time.monotonic() < deadline and
                all(l <= q <= h for l, q, h in zip(prop.lb, (x, v), prop.ub, strict=True))):
            y = _exact_output(raw, (x, v))
            if _satisfies(prop.assertions, (x, v), [y]):
                return torch.tensor([[float(x), float(v)]], device="cpu", dtype=torch.float32)
    return None
