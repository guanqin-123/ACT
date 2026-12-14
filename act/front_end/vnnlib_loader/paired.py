"""Strict reader for two shared-input ACAS networks and an epsilon query."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from act.front_end.vnnlib_loader.dense_box import DECIMAL_LITERAL
from act.front_end.vnnlib_loader.vnnlib_parser import _parse_all_forms


@dataclass(frozen=True)
class PairedQuery:
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    threshold: float


@dataclass(frozen=True)
class DenseNetwork:
    mean: np.ndarray
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _outward(word, direction):
    _require(isinstance(word, str) and len(word) <= 80 and DECIMAL_LITERAL.fullmatch(word),
             "unsupported decimal")
    value = float(word)
    _require(math.isfinite(value) and abs(value) <= 2, "unsupported magnitude")
    result = math.nextafter(value, direction)
    # Avoid building a rational with a huge exponent on malformed input.
    exact = Decimal(word)
    _require(result <= exact if direction < 0 else result >= exact, "failed directed conversion")
    return result


def read_query(path) -> PairedQuery:
    """Recognize the entire VNN-LIB 2.0 formula including every input equality."""
    text = Path(path).read_text()
    text = re.sub(r";[^\n]*", "", text)
    text = re.sub(r"\[\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\]", lambda m: "".join(m[0].split()), text)
    entries = _parse_all_forms(text)
    _require(len(entries) == 14 and entries[0] == ["vnnlib-version", "<2.0>"],
             "expected two networks and eleven assertions")
    for key, declaration in zip("fg", entries[1:3], strict=True):
        relation = [["isomorphic-to", "f"]] if key == "g" else []
        _require(declaration == ["declare-network", key, *relation,
                                 ["declare-input", f"X_{key}", "real", "[1,1,1,5]"],
                                 ["declare-output", f"Y_{key}", "real", "[1,5]"]],
                 "unsupported network declaration")
    forms = entries[3:]
    _require(all(isinstance(form, list) and len(form) == 2 and form[0] == "assert"
                 and isinstance(form[1], list) for form in forms), "expected complete assertions")
    lower, upper = [], []
    for i in range(5):
        f, g = (f"X_{key}[0,0,0,{i}]" for key in "fg")
        op, up, down = forms[i][1]
        _require(op == "and" and len(up) == len(down) == 3 and up[:2] == ["<=", f]
                 and down[:2] == [">=", f], "unexpected input bound")
        lower.append(_outward(down[2], -math.inf))
        upper.append(_outward(up[2], math.inf))
        _require(lower[-1] < upper[-1] and forms[i+5][1] == ["==", f, g],
                 "invalid shared input box")
    out = forms[-1][1]
    _require(len(out) == 6 and out[0] == "or", "incomplete output property")
    thresholds = []
    for i, term in enumerate(out[1:]):
        f, g = (f"Y_{key}[0,{i}]" for key in "fg")
        op, up, down = term
        _require(op == "or" and len(up) == len(down) == 3 and up[:2] == [">", g]
                 and down[:2] == ["<", g] and len(up[2]) == len(down[2]) == 3
                 and up[2][:2] == ["+", f] and down[2][:2] == ["-", f],
                 "unexpected difference property")
        thresholds.extend(_outward(t[2][2], -math.inf) for t in (up, down))
    _require(min(thresholds) > 0., "expected a positive difference threshold")
    return PairedQuery(tuple(lower), tuple(upper), min(thresholds))


def read_dense_network(path) -> DenseNetwork:
    """Accept only an uninterrupted chain with embedded finite float weights."""
    import onnx

    net = onnx.load_model_from_string(Path(path).read_bytes())
    onnx.checker.check_model(net)
    graph = net.graph
    _require([(o.domain, o.version) for o in net.opset_import] == [("", 8)]
             and not net.functions and not net.training_info and not graph.sparse_initializer,
             "expected plain ONNX opset 8")
    weights = {}
    for t in graph.initializer:
        _require(t.data_type == onnx.TensorProto.FLOAT and not t.external_data
                 and t.name not in weights, "expected unique embedded binary32 tensors")
        a = onnx.numpy_helper.to_array(t).astype(np.float64)
        _require(np.isfinite(a).all() and np.abs(a).max() <= 2**16, "invalid parameters")
        weights[t.name] = a
    node_in, = (n for n in graph.input if n.name not in weights)
    node_out, = graph.output
    for t, shape in ((node_in, (1, 1, 1, 5)), (node_out, (1, 5))):
        tt = t.type.tensor_type
        _require(tt.elem_type == onnx.TensorProto.FLOAT and
                 tuple(d.dim_value for d in tt.shape.dim) == shape, "invalid ONNX tensor")
    nodes = iter(graph.node)
    tip = node_in.name

    def step(op, shape=None):
        nonlocal tip
        node = next(nodes, None)
        _require(node is not None and not node.domain and node.op_type == op and len(node.output) == 1
                 and len(node.input) == 1 + (shape is not None) and node.input[0] == tip,
                 f"unexpected edge or operation at {op}")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        _require(not attrs or (op == "Flatten" and attrs == {"axis": 1}), "unsupported attributes")
        tip = node.output[0]
        if shape is not None:
            tensor = weights.pop(node.input[1])
            _require(tensor.shape == shape, "incorrect parameter shape")
            return tensor

    mean = step("Sub", (1, 1, 1, 5)).ravel()
    step("Flatten")
    layers = []
    for dim, width in zip([5]+[50]*6, [50]*6+[5], strict=True):
        layers.append((step("MatMul", (dim, width)), step("Add", (width,))))
        if width == 50:
            step("Relu")
    _require(not weights and next(nodes, None) is None and tip == node_out.name,
             "unexpected final node or unused constants")
    return DenseNetwork(mean, tuple(layers))


def read_pair(encoded_onnx):
    paths = json.loads(encoded_onnx) if isinstance(encoded_onnx, str) else encoded_onnx
    _require(isinstance(paths, (list, tuple)) and len(paths) == 2
             and all(isinstance(p, (str, Path)) for p in paths), "expected two ONNX paths")
    return tuple(read_dense_network(path) for path in paths)
