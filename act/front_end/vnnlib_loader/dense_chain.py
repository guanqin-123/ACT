"""Validate an ONNX affine/ReLU chain and lower it to y = W x + b.

A match covers the entire single-input, single-output graph. Operator
signatures, dataflow, constant ownership and matrix orientation are checked
before any downstream algorithm can consume the parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from act.util.device_manager import require_gradual_underflow


@dataclass(frozen=True)
class DenseChain:
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    operators: tuple[str, ...]

    @property
    def inputs(self) -> int:
        return self.layers[0][0].shape[1]

    @property
    def outputs(self) -> int:
        return len(self.layers[-1][1])


def vector_width(value) -> int:
    import onnx
    tensor = value.type.tensor_type
    dims = tensor.shape.dim
    if (tensor.elem_type != onnx.TensorProto.FLOAT or len(dims) != 2
            or (dims[0].HasField("dim_value") and dims[0].dim_value != 1)
            or not 1 <= dims[1].dim_value <= 4096):
        raise ValueError("expected one binary32 feature vector")
    return dims[1].dim_value


def embedded_array(item, *, allow_indices=False) -> np.ndarray:
    """Widen embedded floats before device transfer. Never cast indices to float."""
    import onnx
    if (item.external_data or item.data_location == onnx.TensorProto.EXTERNAL
            or item.HasField("segment")):
        raise ValueError("expected a complete embedded tensor")
    if allow_indices and item.data_type == onnx.TensorProto.INT64:
        return onnx.numpy_helper.to_array(item).copy()
    if item.data_type != onnx.TensorProto.FLOAT:
        raise ValueError("expected binary32 parameters")
    data = onnx.numpy_helper.to_array(item).astype(np.float64)
    if not np.isfinite(data).all():
        raise ValueError("nonfinite parameter")
    return data


def embedded_parameters(model, *, allow_indices=False) -> dict[str, np.ndarray]:
    """Check the standard operator domain and reject external or mutable weights."""
    import onnx
    require_gradual_underflow()
    graph = model.graph
    if (len(model.opset_import) != 1 or model.opset_import[0].domain
            or not 8 <= model.opset_import[0].version <= 22 or model.functions
            or model.training_info or graph.sparse_initializer):
        raise ValueError("unsupported ONNX execution contract")
    inputs = {v.name for v in graph.input}
    params = {}
    for item in graph.initializer:
        if item.name in params or item.name in inputs:
            raise ValueError("expected unique embedded constants")
        params[item.name] = embedded_array(item, allow_indices=allow_indices)
    onnx.checker.check_model(model)
    return params


def gemm(node, params, previous, width):
    """Return an output-major matrix for a unit-scale, non-transposed input."""
    import onnx
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    if (node.domain or node.op_type != "Gemm" or len(node.input) != 3
            or len(node.output) != 1 or node.input[0] != previous
            or attrs.keys() - {"alpha", "beta", "transA", "transB"}
            or attrs.get("transA", 0) != 0 or attrs.get("transB", 0) not in (0, 1)
            or attrs.get("alpha", 1.) != 1. or attrs.get("beta", 1.) != 1.):
        raise ValueError("unsupported Gemm semantics")
    w, b = (params.pop(name) for name in node.input[1:])
    weight = w if attrs.get("transB", 0) else w.T
    if b.ndim != 1 or weight.shape != (len(b), width):
        raise ValueError("Gemm weight or bias dimensions")
    return weight, b


def _edge(node, op, previous, arity):
    if (node.domain or node.op_type != op or node.attribute or len(node.output) != 1
            or len(node.input) != arity or node.input[0] != previous):
        raise ValueError(f"unexpected {op} edge or attributes")
    return node.output[0]


def gemm_relu_chain(model) -> tuple[int, tuple[tuple[np.ndarray, np.ndarray] | None, ...]]:
    """Retain every activation, including adjacent affine maps, for exact replay.

    Each pair is in output-major orientation. A None step is a ReLU. The
    caller can check a suffix without assuming a particular prefix layout.
    """
    (x,), (y,) = model.graph.input, model.graph.output
    inputs = width = vector_width(x)
    if not 1 <= len(model.graph.node) <= 64:
        raise ValueError("unsupported Gemm chain length")
    params = embedded_parameters(model)
    tip = x.name
    steps = []
    for node in model.graph.node:
        if node.op_type == "Relu":
            tip = _edge(node, "Relu", tip, 1)
            steps.append(None)
            continue
        weight, bias = gemm(node, params, tip, width)
        width = len(bias)
        if not 1 <= width <= 4096:
            raise ValueError("unsupported Gemm layer width")
        steps.append((weight, bias))
        tip = node.output[0]
    if width != vector_width(y) or tip != y.name or params:
        raise ValueError("unconsumed Gemm parameters or output")
    return inputs, tuple(steps)


def lower_dense(model, device) -> DenseChain:
    """A Gemm or MatMul/Add per affine map, one ReLU between adjacent maps."""
    (x,), (y,) = model.graph.input, model.graph.output
    width, outputs = vector_width(x), vector_width(y)
    if not 1 <= len(model.graph.node) <= 96:
        raise ValueError("unsupported chain length")
    params = embedded_parameters(model)
    tip, layers, ops = x.name, [], []
    nodes = iter(model.graph.node)
    for entry in nodes:
        node = entry
        if layers:
            tip = _edge(node, "Relu", tip, 1)
            node = next(nodes, None)
            if node is None:
                raise ValueError("missing final affine map")
        ops.append(node.op_type)
        if node.op_type == "Gemm":
            weight, bias = gemm(node, params, tip, width)
            tip = node.output[0]
        else:
            tip = _edge(node, "MatMul", tip, 2)
            weight = params.pop(node.input[1]).T
            add = next(nodes, None)
            if add is None:
                raise ValueError("missing dense bias")
            tip = _edge(add, "Add", tip, 2)
            bias = params.pop(add.input[1])
        if (bias.ndim != 1 or not 1 <= len(bias) <= 2048
                or weight.shape != (len(bias), width)):
            raise ValueError("invalid affine map dimensions")
        width = len(bias)
        layers.append((torch.from_numpy(weight).contiguous().to(device),
                       torch.from_numpy(bias).to(device)))
    if params or tip != y.name or width != outputs:
        raise ValueError("unconsumed parameter or graph output mismatch")
    return DenseChain(tuple(layers), tuple(ops))


def read_dense(path, device) -> DenseChain:
    import onnx
    path = Path(path)
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("dense reader size limit")
    return lower_dense(onnx.load_model_from_string(path.read_bytes()), device)
