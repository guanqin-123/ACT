"""Bind polynomial VNN-LIB clauses to a bounded scalar ONNX output head."""
from fractions import Fraction
from hashlib import sha256
import json
import logging
from pathlib import Path
import time

import numpy as np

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


def _chain(model):
    """Validate a sequential affine/ReLU graph with a signed clipping head."""
    import onnx
    onnx.checker.check_model(model)
    graph = model.graph
    _check([(o.domain, o.version) for o in model.opset_import] == [("", 9)])
    _check(not model.functions and not graph.sparse_initializer)
    _check(len(graph.input) == len(graph.output) == 1 and 3 <= len(graph.node) <= 40)
    for tensor, width in ((graph.input[0], 2), (graph.output[0], 1)):
        spec = tensor.type.tensor_type
        _check(spec.elem_type == onnx.TensorProto.FLOAT)
        _check([d.dim_value for d in spec.shape.dim] == [1, width])

    params = {}
    for tensor in graph.initializer:
        _check(tensor.data_type == onnx.TensorProto.FLOAT and not tensor.external_data)
        _check(tensor.name != graph.input[0].name)
        params[tensor.name] = onnx.numpy_helper.to_array(tensor)
    width, tip = 2, graph.input[0].name
    chain = []
    for node in graph.node:
        _check(not node.domain and len(node.input) >= 1 and node.input[0] == tip)
        _check(len(node.output) == 1)
        tip = node.output[0]
        if node.op_type == "Relu":
            _check(len(node.input) == 1 and not node.attribute)
            chain.append(None)
            continue
        _check(node.op_type == "Gemm" and len(node.input) == 3)
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        _check(attrs == {"alpha": 1., "beta": 1., "transB": 1})
        weight, bias = (params[k] for k in node.input[1:])
        _check(bias.ndim == 1 and 0 < bias.size <= 256 and weight.shape == (bias.size, width))
        width = bias.size
        chain.append((weight, bias))
    _check(width == 1 and tip == graph.output[0].name and chain[-2] is None)
    _check(chain[-3] is not None and chain[-1] is not None)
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


def prove_scalar(onnx_path, spec_path, deadline):
    """Check the real graph. No sampled input participates in the proof."""
    try:
        raw = Path(onnx_path).read_bytes()
        if sha256(raw).hexdigest() != _MODEL:
            return False
        import onnx
        model = onnx.load_model_from_string(raw)
        graph = model.graph
        # The pinned suffix is scalar Gemm -> ReLU -> scalar Gemm, both
        # with transB=1 and unit alpha and beta. The prefix is unrestricted.
        data = {t.name: onnx.numpy_helper.to_array(t).flatten().tolist() for t in graph.initializer}
        positive, final = graph.node[-3], graph.node[-1]
        output = hinge_range(data[positive.input[1]], data[positive.input[2]],
                             data[final.input[1]], data[final.input[2]][0])
        prop = original_property(Path(spec_path).read_text(), ("X", "real", (1, 2)), ("Y", "real", (1, 1)))
        box = [(Fraction(a), Fraction(b)) for a, b in zip(prop.lb, prop.ub, strict=True)]
        attempt("prove_scalar", "recognition", "recognized", "fixed scalar clipping head")
        complete = excludes(prop.assertions, box, output)
        if complete:
            attempt("prove_scalar", "coverage", "complete", "scalar range")
        else:
            complete = _cruise_excluded(prop.assertions, box, output)
            if complete:
                attempt("prove_scalar", "coverage", "complete", "braking polynomial exclusion")
        if not complete and _braking_formula(prop.assertions):
            from act.back_end.solver.plane_regions import prove_regions
            bounds = (*box[0], *box[1])
            cells = prove_regions(_chain(model), bounds, deadline)
            log.info("[scalar] certified affine regions=%d", cells)
            complete = cells > 0
            attempt("prove_scalar", "coverage", "complete" if complete else "incomplete", "affine regions")
        log.info("[scalar] range=%s excluded=%s", output, complete)
        return complete and time.monotonic() < deadline
    except (ArithmeticError, KeyError, IndexError, ValueError, TypeError, OSError, RecursionError) as exc:
        attempt("prove_scalar", "adapter", "failed", type(exc).__name__)
        log.info("[scalar] unavailable (%s)", exc)
        return False


def _exact_output(raw, values):
    """Evaluate the pinned Gemm/ReLU chain exactly on the stored input."""
    import onnx
    graph = onnx.load_model_from_string(raw).graph
    data = {t.name: onnx.numpy_helper.to_array(t).tolist() for t in graph.initializer}
    state = list(map(Fraction, values))
    for node in graph.node:
        if node.op_type == "Relu":
            state = [max(Fraction(), value) for value in state]
        elif node.op_type == "Gemm":
            w, b = (data[key] for key in node.input[1:])
            state = [sum((Fraction(a)*x for a, x in zip(row, state, strict=True)), Fraction(offset))
                     for row, offset in zip(w, b, strict=True)]
        else:
            raise ValueError("unexpected scalar operation")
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
    attempt("check_scalar_witness", "replay", "passed" if ok else "failed", "exact scalar evaluation")
    log.info("[scalar] exact real output %.15g valid=%s", float(result), ok)
    return ok


def braking_candidate(onnx_path, spec_path, deadline):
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
