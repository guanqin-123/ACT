"""Direct FX lowering for single-image, floating-point ONNX convolution graphs.

Retain the original edges, initializer values and BatchNorm operators. A
graph outside this operator and shape contract goes to the general importer
in its entirety. No partial conversion or simplified weights are reused.
"""
from __future__ import annotations

import math
import operator
from typing import NamedTuple

import torch
from torch import fx, nn

# These opsets share the same inference semantics for the forms below.
_OPERATORS = {"Conv", "BatchNormalization", "Relu", "Add", "Flatten", "Gemm"}


class ConvShapes(NamedTuple):
    """I/O shapes propagated along every edge of an imported inference graph."""
    input: torch.Size
    output: torch.Size


def _operator(op, attrs, shape, params):
    """Return the exact module and its non-batch output shape, or decline."""
    if op == "Relu" and not params:
        return nn.ReLU(), shape
    if op == "Flatten" and not params and attrs.get("axis", 1) == 1:
        return nn.Flatten(1), (math.prod(shape),)
    if op == "Conv" and len(shape) == 3 and len(params) in (1, 2):
        weight = params[0]
        if (weight.ndim != 4 or weight.size(1) != shape[0] or attrs.get("group", 1) != 1
                or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
                or attrs.get("dilations", [1, 1]) != [1, 1]):
            return None
        channels = weight.size(0)
        kernel = list(weight.shape[2:])
        stride = attrs.get("strides", [1, 1])
        pad = attrs.get("pads", [0] * 4)
        if (attrs.get("kernel_shape", kernel) != kernel or len(stride) != 2 or min(stride) < 1
                or len(pad) != 4 or pad[:2] != pad[2:] or min(pad) < 0
                or (len(params) == 2 and params[1].shape != (channels,))):
            return None
        out = tuple((n + 2*p - k) // s + 1
                    for n, p, k, s in zip(shape[1:], pad[:2], kernel, stride, strict=True))
        if min(out) < 1:
            return None
        module = nn.Conv2d(shape[0], channels, tuple(kernel), tuple(stride), tuple(pad[:2]),
                           bias=len(params) == 2, device="cpu", dtype=weight.dtype)
        module.weight.copy_(weight)
        if len(params) == 2:
            module.bias.copy_(params[1])
        return module, (channels, *out)
    if op == "BatchNormalization" and len(shape) == 3 and len(params) == 4:
        eps = attrs["epsilon"]
        if (not math.isfinite(eps) or eps <= 0 or any(t.shape != (shape[0],) for t in params)
                or bool((params[3] < 0).any())):
            return None
        module = nn.BatchNorm2d(shape[0], eps=eps, momentum=1. - attrs["momentum"],
                                device="cpu", dtype=params[0].dtype)
        module.weight.copy_(params[0])
        module.bias.copy_(params[1])
        module.running_mean.copy_(params[2])
        module.running_var.copy_(params[3])
        return module, shape
    if op == "Gemm" and len(shape) == 1 and len(params) in (1, 2):
        if (attrs.get("alpha", 1.) != 1. or attrs.get("beta", 1.) != 1.
                or attrs.get("transA", 0) or attrs.get("transB", 0) not in (0, 1)):
            return None
        weight = params[0] if attrs.get("transB", 0) else params[0].T
        if (weight.ndim != 2 or weight.size(1) != shape[0]
                or (len(params) == 2 and params[1].shape != (weight.size(0),))):
            return None
        module = nn.Linear(shape[0], weight.size(0), bias=len(params) == 2,
                           device="cpu", dtype=weight.dtype)
        module.weight.copy_(weight)
        if len(params) == 2:
            module.bias.copy_(params[1])
        return module, (weight.size(0),)
    return None


@torch.no_grad()
def try_conv_graph(model) -> fx.GraphModule | None:
    """Recognize a checked ONNX inference DAG before loading optional converters."""
    import onnx

    g = model.graph
    if (len(model.opset_import) != 1 or model.opset_import[0].domain
            or not 11 <= model.opset_import[0].version <= 13 or model.functions or model.training_info
            or len(g.input) != 1 or len(g.output) != 1 or g.sparse_initializer
            or not any(n.op_type == "Conv" for n in g.node)
            or any(n.op_type not in _OPERATORS or n.domain or len(n.output) != 1 for n in g.node)):
        return None
    x, y = g.input[0], g.output[0]
    if any(v.type.tensor_type.elem_type != onnx.TensorProto.FLOAT for v in (x, y)):
        return None
    dims = [d.dim_value for d in x.type.tensor_type.shape.dim]
    out = [d.dim_value for d in y.type.tensor_type.shape.dim]
    if len(dims) != 4 or min(dims[1:]) <= 0 or len(out) != 2:
        return None
    batch = [v.type.tensor_type.shape.dim[0] for v in (x, y)]
    if any(d.HasField("dim_value") and d.dim_value != 1 for d in batch):
        return None
    # Check the original graph, including schemas, unique names and SSA order.
    onnx.checker.check_model(model, full_check=True)
    weights = {}
    for t in g.initializer:
        if t.name == x.name or t.data_type != onnx.TensorProto.FLOAT or any(d <= 0 for d in t.dims):
            return None
        weights[t.name] = torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
    # The schema stores these defaults as binary32. Keep the original
    # value even when a later independent replay uses binary64.
    schema = onnx.defs.get_schema("BatchNormalization", model.opset_import[0].version)
    defaults = {k: schema.attributes[k].default_value.f for k in ("epsilon", "momentum")}
    graph = fx.Graph()
    values = {x.name: (graph.placeholder("x"), tuple(dims[1:]))}
    modules = {}
    for index, node in enumerate(g.node):
        if not node.input or node.input[0] not in values:
            return None
        parent, shape = values[node.input[0]]
        if node.op_type == "Add":
            if len(node.input) != 2 or node.input[1] not in values:
                return None
            other, other_shape = values[node.input[1]]
            if shape != other_shape or parent is other:
                return None
            result = graph.call_function(operator.add, (parent, other))
        else:
            if any(name not in weights for name in node.input[1:]):
                return None
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "BatchNormalization":
                attrs = defaults | attrs
            built = _operator(node.op_type, attrs, shape, [weights[k] for k in node.input[1:]])
            if built is None:
                return None
            name = f"layer_{index}"
            modules[name], shape = built
            result = graph.call_module(name, (parent,))
        values[node.output[0]] = result, shape
    if y.name not in values or values[y.name][1] != (out[1],):
        return None
    graph.output(values[y.name][0])
    if any(not n.users for n in graph.nodes if n.op != "output"):
        return None
    lowered = fx.GraphModule(modules, graph).eval()
    lowered.meta["act_io"] = ConvShapes(torch.Size((1, *dims[1:])), torch.Size((1, *shape)))
    return lowered
