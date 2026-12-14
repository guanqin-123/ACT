"""Checked active and reactive line-flow limits for a recognized ONNX graph."""
from fractions import Fraction
import math
import logging
from pathlib import Path
import re
import time

import numpy as np
import torch

from act.back_end.interval_arithmetic import Ball
from act.back_end.solver.power_flow import active_balance, angle_vertices, head_bounds, thermal_upper
from vnncomp.box_formula import endpoint, vector_box
from vnncomp.graph_contract import Coefficients, identify
from vnncomp.run_evidence import attempt

log = logging.getLogger("act.vnncomp.runner")


# Bind all operations and physical constants. Only the four initial Gemms
# have learned weights and biases. Each layout fixes the prefix slice,
# sigmoid or spline, elementwise scale and bias, and both concatenations.
# Tuple fields are input width, output width and use of a spline.
_PROGRAMS = (
    ("15b786b8bdd4500396cbc7c63f6511ea71e05db4ee8c817ff5903dc7541fd888",
     "981c18e03b8f744a3d3a08e92270169a73d5672412efc4f1f09473a68b8d7652", (198, 1696, True)),
    ("a8502fc1df8befe3e030a3a137a317421611d8fc4e4730fd3a1f990428420056",
     "21483386503254e8b21a248c4815d24335c91e51ebdf92638e89de2b3f7dbf2e", (198, 1696, True)),
    ("3d0349900e62a5a4f9150ecca398ab1b87a718ece18cccc52b6f808b58161834",
     "edffa34df864e56380b6396f10b4334b6ac127dd778d3e9eae7db29d4e988000", (198, 1696, False)),
    ("afb5bb882f367317a8a657728859340f3474f9e8c0ca8536c90b28ce4f8ddfb3",
     "991d9bf983d3d4d4b70f5511a817c18b6fc269c2ded22096dc4b48dc4bcda352", (22, 186, True)),
    ("d6542b0a23f662490160780403a715f05b80a0e25aa7199cf6e6f2fbed558d11",
     "9f61d287a80fe14aefba4ab6c411fc8771ae668c811296b687406221f3f11984", (22, 186, True)),
    ("70f97f64531637254bc7f0063e25a5ce7a9b67b5a01a707cb0c1392eda30c0ea",
     "18cbdfd70a9773f034e3594be85ae8622365ac11af8d6298a8f10825ad7a2c69", (22, 186, False)),
    ("871370f45a53d8699efbcd030c396224d240b23177cc7b250a4b9ffa8cc34f2e",
     "22e3d57e410422dac75bf2b5dec9b824afff70e5c9581ca1188a36248f34cd59", (402, 3804, True)),
    ("9d903a5ef3d60226ed97e963520a390b9327511f998f07ba3014b445ed367207",
     "7894ed1947b1886f29746b1ec34770ebe761d840a74471ccf966dad53beebdfa", (402, 3804, True)),
    ("1b8656bac13d58e9d8d739731ce5104a5318cb9166b47da1b06247fa813532b9",
     "7905f115270829414bea353c1544e50c367398b20ac9a5c54bbaa2ace9acad52", (402, 3804, False)),
)
HEADS = {reference: head for reference, _, head in _PROGRAMS}
_LAYOUTS = {layout: reference for reference, layout, _ in _PROGRAMS}


def _read_head(path, method, deadline):
    path = Path(path)
    if not time.monotonic() < deadline or path.stat().st_size > 16 * 2**20:
        raise ValueError("outside power adapter budget")
    raw = path.read_bytes()
    reference = identify(raw, method=method, references=HEADS, layouts=_LAYOUTS,
                         policy=Coefficients.PREFIX)
    return raw, HEADS[reference]


def _threshold(text, above):
    # Enclose both the real decimal and its single-precision interpretation.
    # Reject ambiguities at binary32 midpoints. Keeping exact rationals here
    # permits strict sigmoid inequalities at a rounded endpoint.
    exact = Fraction(text)
    if abs(exact) >= 100:
        raise ValueError("out of range")
    x = np.float32(float(exact))
    rounded = Fraction(float(x))
    before, after = (Fraction(float(np.nextafter(x, np.float32(d))))
                     for d in (-math.inf, math.inf))
    if not before + rounded < 2 * exact < after + rounded:
        raise ValueError("ambiguous single precision endpoint")
    return (min if above else max)(exact, rounded)


def head_formula(path, n, m):
    lo, hi, lines = vector_box(path, n, m)
    if next(lines) != "(assert (or":
        raise ValueError("expected union")
    rows = []
    for line in lines:
        if line == "))":
            if not rows or next(lines, None) is not None:
                raise ValueError("empty or trailing property")
            return Ball.endpoints(_double(lo), _double(hi)), rows
        match = re.fullmatch(r"\(and \((>=|<=) Y\[0,([0-9]+)\] (-?[0-9]+\.[0-9]+)\)\)", line)
        if not match:
            raise ValueError("unsupported disjunct")
        above = match[1] == ">="
        rows.append((int(match[2]), above, _threshold(match[3], above)))
    raise ValueError("incomplete property")


def _double(x):
    return torch.tensor(x, device="cpu", dtype=torch.float64)


def _graph(raw, spline):
    """The allowlist fixes the operator sequence and the order of the output blocks."""
    import onnx
    graph = onnx.load_model_from_string(raw).graph
    arrays = {i.name: _double(onnx.numpy_helper.to_array(i).copy()) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            arrays[node.output[0]] = _double(onnx.numpy_helper.to_array(node.attribute[0].t).copy())

    def param(node, position):
        return arrays[graph.node[node].input[position]]

    width = len(param(6, 2))
    lines = len(param(57 if spline else 52, 1))
    return graph, arrays, param, width, lines


def _thermal_formula(path, n, m, width, line_count):
    lo, hi, lines = vector_box(path, n, m)
    output, threshold = endpoint(lines, "assert", ">=", "Y")
    # Base outputs precede four vectors of signed flows, two thermal
    # excess vectors and finally active and reactive balance at each bus.
    line = output - (width + 4 * line_count)
    if not 0 <= line < line_count or next(lines, None) is not None:
        raise ValueError("unsupported thermal property")
    return Ball.endpoints(_double(lo), _double(hi)), line, threshold


def _balance_rows(graph, arrays, inputs, width, line_count, rows, device):
    start = width + 6 * line_count
    buses = len(arrays[graph.node[158].output[0]])
    # The checked 14-bus graph ends with two equal-length blocks, P then Q.
    # Other registered graphs keep the previous active-only path.
    reactive = any(row >= start + buses for row, _, _ in rows)
    if reactive and (buses != 14 or len(inputs) != 22 or len(graph.node) != 168):
        return False
    if not rows or any(not start <= row < start + 2*buses for row, _, _ in rows):
        return False
    arrays = {k: v.to(device) for k, v in arrays.items()}
    inputs = Ball(inputs.mid.to(device), inputs.rad.to(device))
    state = {j: arrays[node.output[0]] if node.op_type == "Constant" else
             tuple(arrays[arg] for arg in node.input[1:] if arg in arrays)
             for j, node in enumerate(graph.node)}
    attempt("prove_power", "recognition", "recognized",
            "fixed active and reactive balance" if reactive else "fixed active balance")
    bound = active_balance(state, inputs, include_reactive=reactive)
    lower, upper = bound.lo.cpu(), bound.hi.cpu()
    log.info("[power] balance bound device=%s, rows=%d", bound.device, len(rows))
    for index, above, threshold in rows:
        edge = float((upper if above else lower)[index - start])
        log.info("[power] %s balance index=%d edge=%.10g",
                 "reactive" if index >= start + buses else "active", (index-start) % buses, edge)
        if not math.isfinite(edge) or (edge >= threshold if above else edge <= threshold):
            return False
    return True


def prove_power(onnx_path, vnnlib_path, deadline, *, device="cpu"):
    """Fail closed on unknown graphs, unsupported properties or inconclusive bounds."""
    try:
        raw, (n, m, spline) = _read_head(onnx_path, "prove_power", deadline)
        graph, arrays, param, width, lines = _graph(raw, spline)
        try:
            inputs, index, threshold = _thermal_formula(vnnlib_path, n, m, width, lines)
        except (StopIteration, ValueError):
            inputs, rows = head_formula(vnnlib_path, n, m)
            if not spline and rows and rows[0][0] >= width:
                passed = _balance_rows(graph, arrays, inputs, width, lines, rows, device)
            else:
                attempt("prove_power", "recognition", "recognized",
                        "fixed spline head" if spline else "fixed sigmoid head")
                passed = head_bounds(param, inputs, rows, spline)
            log.info("[power] checked %d inequalities, excluded=%s", len(rows), passed)
            return passed and time.monotonic() < deadline
        attempt("prove_power", "recognition", "recognized", "fixed thermal limit")
        upper = thermal_upper(param, inputs, index, deadline,
                              residual=len(graph.node) == 227, native=not spline)
        log.info("[power] thermal index=%d upper=%.10g threshold=%.10g", index, upper, threshold)
        return bool(np.isfinite(upper) and upper < threshold and time.monotonic() < deadline)
    except (TimeoutError, StopIteration, ValueError, TypeError, RuntimeError, OSError,
            KeyError, IndexError, ArithmeticError) as exc:
        attempt("prove_power", "adapter", "failed", type(exc).__name__)
        log.info("[power] unavailable (%s)", exc)
        return False


def power_candidate(onnx_path, vnnlib_path, device, deadline):
    """Return only a phase-support proposal, leaving strict replay to the runner."""
    from vnncomp.onnx_replay import _endpoints, original_forward
    from vnncomp.witness_check import original_property, _satisfies

    try:
        if time.monotonic() >= deadline:
            return None
        raw, (n, m, spline) = _read_head(onnx_path, "power_candidate", deadline)
        if n != 402:
            return None
        _, _, param, width, lines = _graph(raw, spline)
        _, index, _ = _thermal_formula(vnnlib_path, n, m, width, lines)
        decls = (("X", "float32", (1, n)), ("Y", "float32", (1, m)))
        prop = original_property(Path(vnnlib_path).read_text(), *decls)
        lo, hi = _endpoints(prop.lb, True), _endpoints(prop.ub, False)
        if not bool((lo <= hi).all()):
            return None
        attempt("power_candidate", "recognition", "recognized", "fixed thermal limit")
        forward = original_forward(onnx_path, decls)
        low, high = (v.to(device=device, dtype=torch.float64) for v in (lo, hi))
        for vertex in angle_vertices(param, index, not spline, low, high, deadline):
            x = vertex.to(device="cpu", dtype=torch.float32)
            y = forward(x)
            if (_satisfies(prop.assertions, x.flatten().tolist(), y.flatten().tolist())
                    and time.monotonic() < deadline):
                log.info("[power] recovered a line-flow candidate for original-model replay")
                return x
    except (TimeoutError, StopIteration, ValueError, TypeError, RuntimeError, OSError,
            KeyError, IndexError, ArithmeticError) as exc:
        attempt("power_candidate", "adapter", "failed", type(exc).__name__)
        log.info("[power] no phase-support candidate (%s)", exc)
    return None
