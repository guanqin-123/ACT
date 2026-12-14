"""Recognize a ReLU controller and a linear shortcut with a signed error head."""
from __future__ import annotations

import numpy as np
import torch

from act.front_end.vnnlib_loader.dense_chain import embedded_parameters, gemm, vector_width


def signed_predictor(model, device):
    """Check [f(x) - g(x[k:]), g(x[k:]) - f(x)] using graph edges, including Slice."""
    import onnx

    (x,), (y,) = model.graph.input, model.graph.output
    inputs = width = vector_width(x)
    nodes = model.graph.node
    if (len(model.opset_import) != 1 or model.opset_import[0].version < 10 or vector_width(y) != 2 or width > 256
            or not 10 <= len(nodes) <= 72):
        raise ValueError("unsupported controller dimensions")
    # Eight operations following the controller head implement the suffix
    # slice (four integer constants), prediction, concatenation and difference.
    body = nodes[:-9]
    if (len(body) % 2 != 1 or [node.op_type for node in nodes[-9:]] !=
            ["MatMul", "Constant", "Constant", "Constant", "Constant",
             "Slice", "MatMul", "Concat", "MatMul"]):
        raise ValueError("incomplete controller chain")
    params = embedded_parameters(model)

    def edge(node, op, args):
        if (node.domain or node.op_type != op or tuple(node.input) != args
                or len(node.output) != 1 or node.attribute):
            raise ValueError(f"unexpected edge or attributes on {op}")
        return node.output[0]

    def tensor(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(device)

    tip, weights, bias = x.name, [], []
    for i, node in enumerate(body):
        if i % 2:
            tip = edge(node, "Relu", (tip,))
            continue
        w, b = gemm(node, params, tip, width)
        if not 1 <= len(b) <= 256:
            raise ValueError("controller exceeds the reduction error budget")
        weights.append(tensor(w.T))
        bias.append(tensor(b))
        tip, width = node.output[0], len(b)

    def product(node, source, shape):
        name = node.input[1]
        result = edge(node, "MatMul", (source, name))
        matrix = params.pop(name)
        if matrix.shape != shape:
            raise ValueError("incompatible controller head")
        return result, tensor(matrix.T)

    control, head = product(nodes[-9], tip, (width, 1))
    constants = {}
    for node in nodes[-8:-4]:
        if (node.domain or node.op_type != "Constant" or node.input or len(node.output) != 1
                or len(node.attribute) != 1 or node.attribute[0].name != "value"):
            raise ValueError("expected constant slice arguments")
        value = node.attribute[0].t
        if (value.data_type != onnx.TensorProto.INT64 or list(value.dims) != [1]
                or value.external_data or value.data_location == onnx.TensorProto.EXTERNAL):
            raise ValueError("invalid slice argument")
        constants[node.output[0]] = int(onnx.numpy_helper.to_array(value).item())
    part = nodes[-4]
    start, end, axis, stride = (constants.pop(k) for k in part.input[1:])
    if not (0 <= start < inputs <= end and axis == stride == 1):
        raise ValueError("expected a contiguous suffix of the input")
    sliced = edge(part, "Slice", (x.name, *part.input[1:]))
    prediction, shortcut = product(nodes[-3], sliced, (inputs - start, 1))
    concat = nodes[-2]
    if (concat.op_type != "Concat" or concat.domain or tuple(concat.input) != (control, prediction)
            or len(concat.output) != 1 or len(concat.attribute) != 1
            or concat.attribute[0].name != "axis" or concat.attribute[0].i != 1):
        raise ValueError("unsupported concatenation")
    result, diff = product(nodes[-1], concat.output[0], (2, 2))
    if (params or constants or result != y.name
            or not torch.equal(diff, head.new_tensor([[1., -1.], [-1., 1.]]))):
        raise ValueError("expected both signed controller errors")
    signed = torch.cat((head, -head))
    skip = torch.cat((head.new_zeros((2, start)), torch.cat((-shortcut, shortcut))), dim=1)
    return weights, bias, [w.abs() for w in weights], signed, skip
