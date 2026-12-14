"""Lower a single static affine/ReLU chain with an open scalar safety interval."""
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import re

import numpy as np
import onnx
import torch

from .dense_box import DECIMAL_LITERAL
from .vnnlib_parser import VNNLibParseError, _parse_all_forms


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _decimal(word):
    _require(isinstance(word, str) and len(word) <= 80 and DECIMAL_LITERAL.fullmatch(word),
             "expected finite decimal")
    value = Decimal(word)
    _require(math.isfinite(float(value)), "decimal outside binary64 range")
    return value


def _directed(value, up):
    rounded = float(value)
    if (up and rounded < value) or (not up and rounded > value):
        rounded = math.nextafter(rounded, math.inf if up else -math.inf)
    _require(math.isfinite(rounded), "no finite directed bound")
    return rounded


def _box(path, width, device):
    text = re.sub(r";[^\n]*", "", Path(path).read_text())
    text = re.sub(r"\[\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\]", lambda m: "".join(m[0].split()), text)
    forms = _parse_all_forms(text)
    _require(len(forms) == 2 * width + 3 and forms[0] == ["vnnlib-version", "<2.0>"],
             "expected a complete VNN-LIB 2.0 box and one output assertion")
    decl = forms[1]
    _require(isinstance(decl, list) and len(decl) == 4 and decl[0] == "declare-network"
             and isinstance(decl[1], str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", decl[1])
             and decl[2:] == [["declare-input", "X", "float32", f"[1,{width}]"],
                              ["declare-output", "Y", "float32", "[1,1]"]],
             "unsupported network declaration")
    _require(all(isinstance(f, list) and len(f) == 2 and f[0] == "assert"
                 and isinstance(f[1], list) for f in forms[2:]), "expected assertions")
    inputs = {f"X[0,{i}]": {} for i in range(width)}
    for _, row in forms[2:-1]:
        _require(len(row) == 3 and row[0] in ("<=", ">=") and isinstance(row[1], str)
                 and row[1] in inputs and row[0] not in inputs[row[1]], "invalid input bound")
        inputs[row[1]][row[0]] = _decimal(row[2])
    # Exactly 2*width distinct bounds implies that every coordinate is covered.
    _require(all(pair[">="] <= pair["<="] for pair in inputs.values()), "empty input box")
    out = forms[-1][1]
    _require(len(out) == 3 and out[0] == "or", "expected two unsafe output tails")
    tails = {}
    for branch in out[1:]:
        _require(isinstance(branch, list) and len(branch) == 2 and branch[0] == "and"
                 and isinstance(branch[1], list), "unsupported unsafe disjunct")
        row = branch[1]
        _require(len(row) == 3 and row[0] in ("<=", ">=") and row[1] == "Y[0,0]"
                 and row[0] not in tails, "invalid output bound")
        tails[row[0]] = _decimal(row[2])
    # Enlarge the input, shrink the open safety interval. Both comparisons
    # against the returned thresholds must remain strict, including at ties.
    safe_lo, safe_hi = _directed(tails["<="], True), _directed(tails[">="], False)
    _require(safe_lo < safe_hi, "empty inner safety interval")
    lo = [_directed(p[">="], False) for p in inputs.values()]
    hi = [_directed(p["<="], True) for p in inputs.values()]
    return (torch.tensor(lo, dtype=torch.float64, device=device),
            torch.tensor(hi, dtype=torch.float64, device=device), safe_lo, safe_hi)


def _constant(tensor, device):
    _require(tensor.data_location == onnx.TensorProto.DEFAULT and not tensor.external_data
             and not tensor.HasField("segment"), "expected embedded tensors")
    _require(all(d > 0 for d in tensor.dims), "empty parameter")
    if tensor.data_type == onnx.TensorProto.INT64:
        _require(list(tensor.dims) in ([2], [4]), "unsupported shape constant")
        return tuple(onnx.numpy_helper.to_array(tensor).tolist())
    _require(tensor.data_type == onnx.TensorProto.FLOAT, "expected float32 parameters")
    array = onnx.numpy_helper.to_array(tensor)
    _require(np.isfinite(array).all(), "nonfinite parameter")
    return torch.from_numpy(array.astype(np.float64)).to(device)


def _reshape(shape, target):
    _require(isinstance(target, tuple) and target.count(-1) <= 1
             and all(d == -1 or d > 0 for d in target), "invalid reshape target")
    count = math.prod(shape)
    if -1 in target:
        inferred = count // -math.prod(target)
        target = tuple(inferred if d == -1 else d for d in target)
    _require(target[0] == 1 and math.prod(target) == count, "reshape changed batch or size")
    return target[1:]


def _conv(shape, weight, bias, attrs, transpose):
    _require(len(shape) == 3 and weight.ndim == 4, "expected NCHW convolution")
    cin, cout = weight.shape[:2] if transpose else weight.shape[1::-1]
    kh, kw = weight.shape[2:]
    strides = attrs.pop("strides", [1, 1])
    pads = attrs.pop("pads", [0] * 4)
    if transpose:
        _require(attrs.pop("output_padding", [0, 0]) == [0, 0], "unsupported output padding")
    _require(attrs.pop("group", 1) == 1 and attrs.pop("auto_pad", b"NOTSET") == b"NOTSET"
             and attrs.pop("dilations", [1, 1]) == [1, 1] and kh == kw
             and attrs.pop("kernel_shape", [kh, kw]) == [kh, kw] and not attrs,
             "unsupported convolution attributes")
    _require(len(strides) == 2 and strides[0] == strides[1] > 0 and len(pads) == 4
             and pads == [pads[0]] * 4 and pads[0] >= 0, "unsupported strides or pads")
    _require(cin == shape[0] and (bias is None or bias.shape == (cout,)), "bad conv channels")
    s, p = strides[0], pads[0]
    spatial = tuple((d - 1) * s + kh - 2 * p if transpose else (d + 2 * p - kh) // s + 1
                    for d in shape[1:])
    _require(min(spatial) > 0, "empty convolution output")
    return (cout, *spatial), ("transpose" if transpose else "conv", weight, bias, s, p)


def _layer(kind, shape, params, attrs):
    if kind == "Reshape":
        _require(len(params) == 1 and attrs.pop("allowzero", 0) == 0 and not attrs,
                 "unsupported reshape")
        target = _reshape(shape, params[0])
        return target, ("reshape", target, None, None, None)
    _require(all(isinstance(p, torch.Tensor) for p in params), "expected float parameters")
    if kind == "Relu":
        _require(not params and not attrs, "invalid ReLU")
        return shape, ("relu", None, None, None, None)
    if kind == "BatchNormalization":
        eps = attrs.pop("epsilon", float(np.float32(1e-5)))
        momentum = attrs.pop("momentum", 0.9)
        _require(attrs.pop("training_mode", 0) == 0 and not attrs and math.isfinite(eps)
                 and eps > 0 and math.isfinite(momentum), "unsupported BatchNormalization")
        _require(len(params) == 4 and all(p.shape == (shape[0],) for p in params)
                 and bool((params[3] >= 0).all()), "invalid BatchNormalization parameters")
        return shape, ("bn", (*params, eps), None, None, None)
    _require(kind in ("Gemm", "Conv", "ConvTranspose") and len(params) in (1, 2),
             f"unsupported operation or arity: {kind}")
    weight, bias = params[0], params[1] if len(params) == 2 else None
    if kind != "Gemm":
        return _conv(shape, weight, bias, attrs, kind == "ConvTranspose")
    trans = attrs.pop("transB", 0)
    _require(trans in (0, 1) and attrs.pop("transA", 0) == 0 and attrs.pop("alpha", 1) == 1
             and attrs.pop("beta", 1) == 1 and not attrs, "unsupported Gemm attributes")
    _require(weight.ndim == 2 and len(shape) == 1, "expected matrix Gemm")
    weight = weight if trans else weight.T.contiguous()
    _require(weight.shape[1] == shape[0] and (bias is None or bias.shape == (weight.shape[0],)),
             "bad Gemm shape")
    return (weight.shape[0],), ("linear", weight, bias, None, None)


def _matrix_width(value):
    tensor = value.type.tensor_type
    dims = tuple(d.dim_value for d in tensor.shape.dim)
    _require(tensor.elem_type == onnx.TensorProto.FLOAT and len(dims) == 2
             and dims[0] == 1 and dims[1] > 0, "expected static [1,n] float32 matrix")
    return dims[1]


def load_scalar_cnn(model_path, spec_path, device):
    """Return a sequential graph, an outer input box and inner open output interval."""
    model = onnx.load_model_from_string(Path(model_path).read_bytes())
    graph = model.graph
    _require(len(model.opset_import) == 1 and model.opset_import[0].domain == ""
             and 9 <= model.opset_import[0].version <= 21 and not model.functions
             and not model.training_info and not graph.sparse_initializer, "unsupported ONNX graph")
    _require(len(graph.input) == len(graph.output) == 1 and _matrix_width(graph.output[0]) == 1,
             "expected a single input and scalar output")
    tip = graph.input[0].name
    width = _matrix_width(graph.input[0])
    _require(width <= 64 and all(t.name != tip for t in graph.initializer),
             "unsupported input width or overridable parameters")
    try:
        box = _box(spec_path, width, device)
        onnx.checker.check_model(model, full_check=True)
    except (InvalidOperation, VNNLibParseError, onnx.checker.ValidationError,
            onnx.shape_inference.InferenceError) as exc:
        raise ValueError("invalid specification or ONNX model") from exc
    constants = {t.name: _constant(t, device) for t in graph.initializer}
    shape = (width,)
    ops, used = [], set()
    for node in graph.node:
        _require(node.domain == "" and not getattr(node, "overload", "")
                 and len(node.output) == 1 and node.output[0],
                 "unsupported domain or auxiliary output")
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "Constant":
            _require(not node.input and set(attrs) == {"value"}, "unsupported constant")
            constants[node.output[0]] = _constant(attrs["value"], device)
            continue
        _require(node.input and node.input[0] == tip and all(k in constants for k in node.input[1:]),
                 "expected a sequential chain with constant parameters")
        used.update(node.input[1:])
        shape, op = _layer(node.op_type, shape, [constants[k] for k in node.input[1:]], attrs)
        ops.append(op)
        tip = node.output[0]
    _require(ops and tip == graph.output[0].name and shape == (1,) and used == constants.keys(),
             "expected a complete scalar chain")
    return ops, *box
