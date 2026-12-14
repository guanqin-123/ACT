"""Recognize an exact continuous encoding of Boolean input constraints."""
from __future__ import annotations

import numpy as np


def binary_rows(path):
    """Extract clauses only from a complete, checked two-layer computation.

    For x in [0,1], the second logit is sum(x - ReLU(2x-1)). Each term
    equals min(x,1-x), hence a nonpositive logit forces every x to 0 or 1.
    At such points the first logit is one minus the number of violated
    clauses. Each clause neuron attains one at exactly its forbidden pattern
    and zero after rectification on the rest of the Boolean cube.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    g = model.graph
    if (model.functions or g.sparse_initializer or len(g.input) != 1 or len(g.output) != 1
            or [(d.domain, d.version) for d in model.opset_import] != [("", 9)]
            or [node.op_type for node in g.node] != ["Gemm", "Relu", "Gemm"]):
        raise ValueError("unsupported binary encoding")
    onnx.checker.check_model(model)
    a, relu, b = g.node
    if (any(n.domain or len(n.output) != 1 for n in g.node) or relu.attribute
            or len(relu.input) != 1 or relu.input[0] != a.output[0]
            or a.input[0] != g.input[0].name or b.input[0] != relu.output[0]
            or b.output[0] != g.output[0].name):
        raise ValueError("unexpected graph edges")
    params = {t.name: t for t in g.initializer}
    if g.input[0].name in params:
        raise ValueError("overridable initializer at the input")
    for n in (a, b):
        attrs = {v.name: onnx.helper.get_attribute_value(v) for v in n.attribute}
        if len(n.input) != 3 or attrs != {"alpha": 1., "beta": 1., "transB": 1}:
            raise ValueError("unexpected affine map")

    def tensor(name):
        t = params[name]
        if t.data_type != onnx.TensorProto.FLOAT or t.external_data:
            raise ValueError("expected inline float32 parameters")
        return onnx.numpy_helper.to_array(t).astype(np.float64)

    w, bias, c, d = [tensor(k) for n in (a, b) for k in n.input[1:]]
    h, width = w.shape
    m = h - 2 * width
    for value, size in ((g.input[0], width), (g.output[0], 2)):
        t = value.type.tensor_type
        if t.elem_type != onnx.TensorProto.FLOAT or [x.dim_value for x in t.shape.dim] != [1, size]:
            raise ValueError("unexpected network signature")
    if not 1 <= width <= 512 or not 1 <= m <= 4096 or bias.shape != (h,):
        raise ValueError("unsupported hidden dimensions")
    eye = np.eye(width)
    expected = np.zeros((2, h))
    expected[0, :m] = -1
    expected[1, m:m + width] = 1
    expected[1, m + width:] = -1
    if not (np.array_equal(w[m:m + width], eye) and np.array_equal(w[m + width:], 2 * eye)
            and np.all(bias[m:m + width] == 0) and np.all(bias[m + width:] == -1)
            and np.array_equal(c, expected) and np.array_equal(d, [1, 0])):
        raise ValueError("no exact binary constraint")
    rows = w[:m]
    if not (np.isin(rows, [-1, 0, 1]).all()
            and np.array_equal(bias[:m], 1 - (rows > 0).sum(1))):
        raise ValueError("no exact clause representation")
    return rows
