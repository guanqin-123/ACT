"""Strict lowering of centered dense ReLU networks and shared-input queries."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from act.util.device_manager import require_gradual_underflow
from act.front_end.vnnlib_loader.dense_box import DECIMAL_LITERAL
from act.front_end.vnnlib_loader.vnnlib_parser import _parse_all_forms


# Limits of the binary64 replay in paired_zonotope and advisory_cover.
# Keep every contraction within the original dot-product and reduction budgets.
_MAX_WIDTH = 50
_MAX_HIDDEN = 6
_MAX_FORM_ROWS = 306  # center, shared coordinates and one symbol per hidden ReLU


def _require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class PairedQuery:
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    threshold: float
    outputs: int | None = None  # Absent for in-memory queries without a declaration.

    def check_network(self, network: DenseNetwork) -> None:
        _require(len(self.lower) == len(self.upper) == network.inputs
                 and (self.outputs is None or self.outputs == network.outputs),
                 "property and network dimensions differ")
        _require(math.isfinite(self.threshold) and all(
            math.isfinite(l) and math.isfinite(h) and l <= h
            for l, h in zip(self.lower, self.upper, strict=True)
        ), "invalid property box or threshold")


@dataclass(frozen=True)
class DenseNetwork:
    mean: np.ndarray
    layers: tuple[tuple[np.ndarray, np.ndarray], ...]

    @property
    def inputs(self) -> int:
        return len(self.mean)

    @property
    def outputs(self) -> int:
        return len(self.layers[-1][1])

    @property
    def widths(self) -> tuple[int, ...]:
        return (self.inputs, *(len(b) for _, b in self.layers))

    def validate(self) -> None:
        """Check even programmatically assembled networks before replay."""
        _require(1 <= len(self.layers) <= _MAX_HIDDEN + 1 and self.mean.ndim == 1,
                 "invalid dense depth or input layout")
        _require(all(w.ndim == 2 and b.ndim == 1 for w, b in self.layers),
                 "expected matrix weights and vector biases")
        widths = self.widths
        _require(all(1 <= d <= _MAX_WIDTH for d in widths)
                 and 1 + sum(widths[:-1]) <= _MAX_FORM_ROWS,
                 "dense network exceeds replay budget")
        for (w, b), dim, width in zip(self.layers, widths[:-1], widths[1:], strict=True):
            _require(w.shape == (dim, width) and b.shape == (width,), "incorrect parameter shape")
        for value in (self.mean, *(v for pair in self.layers for v in pair)):
            _require(value.dtype in (np.float32, np.float64) and np.isfinite(value).all()
                     and np.abs(value).max() <= 2**16, "invalid parameters")


def _property_forms(text):
    text = re.sub(r";[^\n]*", "", text)
    text = re.sub(r"\[\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\]", lambda m: "".join(m[0].split()), text)
    return _parse_all_forms(text)


def declared_widths(text: str) -> tuple[int, int]:
    """Read the first two shapes for standalone property inspection.

    Full formula readers must still validate both declarations and all assertions.
    """
    return _widths(_property_forms(text))


def _widths(entries):
    _require(len(entries) >= 2 and isinstance(entries[1], list) and len(entries[1]) == 4,
             "expected network declaration")
    widths = []
    shapes = (r"\[1,1,1,([1-9][0-9]*)\]", r"\[1,([1-9][0-9]*)\]")
    for form, pattern in zip(entries[1][2:], shapes, strict=True):
        _require(isinstance(form, list) and len(form) == 4 and isinstance(form[3], str),
                 "expected tensor declaration")
        match = re.fullmatch(pattern, form[3])
        _require(match and int(match[1]) <= _MAX_WIDTH, "unsupported declared width")
        widths.append(int(match[1]))
    return tuple(widths)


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
    entries = _property_forms(Path(path).read_text())
    inputs, outputs = _widths(entries)
    _require(len(entries) == 4 + 2 * inputs and entries[0] == ["vnnlib-version", "<2.0>"],
             "expected two networks, every input bound and equality, and one output assertion")
    for key, declaration in zip("fg", entries[1:3], strict=True):
        relation = [["isomorphic-to", "f"]] if key == "g" else []
        _require(declaration == ["declare-network", key, *relation,
                                 ["declare-input", f"X_{key}", "real", f"[1,1,1,{inputs}]"],
                                 ["declare-output", f"Y_{key}", "real", f"[1,{outputs}]"]],
                 "unsupported network declaration")
    forms = entries[3:]
    _require(all(isinstance(form, list) and len(form) == 2 and form[0] == "assert"
                 and isinstance(form[1], list) for form in forms), "expected complete assertions")
    lower, upper = [], []
    for i in range(inputs):
        f, g = (f"X_{key}[0,0,0,{i}]" for key in "fg")
        op, up, down = forms[i][1]
        _require(op == "and" and len(up) == len(down) == 3 and up[:2] == ["<=", f]
                 and down[:2] == [">=", f], "unexpected input bound")
        lower.append(_outward(down[2], -math.inf))
        upper.append(_outward(up[2], math.inf))
        _require(lower[-1] < upper[-1] and forms[i+inputs][1] == ["==", f, g],
                 "invalid shared input box")
    out = forms[-1][1]
    _require(len(out) == outputs + 1 and out[0] == "or", "incomplete output property")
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
    return PairedQuery(tuple(lower), tuple(upper), min(thresholds), outputs)


def read_dense_network(path) -> DenseNetwork:
    """Accept only an uninterrupted chain with embedded finite float weights."""
    import onnx

    require_gradual_underflow()
    net = onnx.load_model_from_string(Path(path).read_bytes())
    onnx.checker.check_model(net)
    graph = net.graph
    _require([(o.domain, o.version) for o in net.opset_import] == [("", 8)]
             and not net.functions and not net.training_info and not graph.sparse_initializer,
             "expected plain ONNX opset 8")
    weights = {}
    for t in graph.initializer:
        _require(t.data_type == onnx.TensorProto.FLOAT and not t.external_data
                 and t.data_location != onnx.TensorProto.EXTERNAL and t.name not in weights,
                 "expected unique embedded binary32 tensors")
        weights[t.name] = onnx.numpy_helper.to_array(t).astype(np.float64)
    # IR3 requires initializer declarations among graph inputs. In later
    # formats reject overridable parameters when lowering to fixed constants.
    for value in graph.input:
        if value.name in weights:
            _require(net.ir_version < 4, "overridable initializer")
            tt = value.type.tensor_type
            _require(tt.elem_type == onnx.TensorProto.FLOAT
                     and tuple(d.dim_value for d in tt.shape.dim) == weights[value.name].shape,
                     "initializer declaration mismatch")
    node_in, = (n for n in graph.input if n.name not in weights)
    node_out, = graph.output

    def width(t, prefix):
        tt = t.type.tensor_type
        shape = tuple(d.dim_value for d in tt.shape.dim)
        _require(tt.elem_type == onnx.TensorProto.FLOAT and shape[:-1] == prefix
                 and 1 <= shape[-1] <= _MAX_WIDTH, "invalid ONNX tensor")
        return shape[-1]

    inputs, outputs = width(node_in, (1, 1, 1)), width(node_out, (1,))
    # Sub + Flatten, one MatMul/Add per affine map and only internal ReLUs.
    hidden, remainder = divmod(len(graph.node) - 4, 3)
    _require(not remainder and 0 <= hidden <= _MAX_HIDDEN, "invalid dense depth")
    nodes = iter(graph.node)
    tip = node_in.name

    def step(op, *, parameter=False):
        nonlocal tip
        node = next(nodes, None)
        _require(node is not None and not node.domain and node.op_type == op and len(node.output) == 1
                 and len(node.input) == 1 + int(parameter) and node.input[0] == tip,
                 f"unexpected edge or operation at {op}")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        _require(not attrs or (op == "Flatten" and attrs == {"axis": 1}), "unsupported attributes")
        tip = node.output[0]
        if parameter:
            _require(node.input[1] in weights, "expected a fresh constant operand")
            return weights.pop(node.input[1])

    mean = step("Sub", parameter=True)
    _require(mean.shape == (1, 1, 1, inputs), "incorrect mean shape")
    step("Flatten")
    layers = []
    for index in range(hidden + 1):
        layers.append((step("MatMul", parameter=True), step("Add", parameter=True)))
        if index < hidden:
            step("Relu")
    _require(not weights and next(nodes, None) is None and tip == node_out.name,
             "unexpected final node or unused constants")
    network = DenseNetwork(mean.ravel(), tuple(layers))
    network.validate()
    _require(network.outputs == outputs, "output dimension mismatch")
    return network


def read_pair(encoded_onnx):
    paths = json.loads(encoded_onnx) if isinstance(encoded_onnx, str) else encoded_onnx
    _require(isinstance(paths, (list, tuple)) and len(paths) == 2
             and all(isinstance(p, (str, Path)) for p in paths), "expected two ONNX paths")
    first, second = (read_dense_network(path) for path in paths)
    _require(first.widths == second.widths, "non-isomorphic dense shapes")
    return first, second
