"""Recognize exact pairwise extrema in a sequential ONNX ReLU graph."""
from __future__ import annotations

from time import monotonic

import numpy as np


def _require(ok):
    if not ok:
        raise ValueError("unsupported lattice graph")


def _nonzero(x):
    # Ignore signed zeros only. A subnormal coefficient must not disappear
    # on a host that flushes arithmetic on denormals to zero.
    return x.view(np.uint32) << 1


def _pairs(before, after):
    """Check every nonzero, including zero blocks between different pairs.

    ReLU(a+b) - ReLU(-a-b) = a+b. The other two ReLUs sum to |a-b|.
    Thus (a+b ± |a-b|)/2 selects the maximum or minimum exactly.
    """
    n = after.shape[1]
    _require(before.shape[1] == after.shape[0] == 4*n)
    outputs = np.arange(n)
    columns = outputs[:, None]*4 + np.arange(4)
    rows, groups = np.nonzero(_nonzero(before[:, ::4]))
    order = groups.argsort(kind="stable")
    _require(np.array_equal(groups[order], np.repeat(outputs, 2)))
    pair = rows[order].reshape(n, 2)
    _require(np.count_nonzero(_nonzero(before)) == 8*n)
    entries = before[pair[:, :, None], columns[:, None, :]]
    _require((entries == [[1, -1, -1, 1], [1, -1, 1, -1]]).all())
    _require(np.count_nonzero(_nonzero(after)) == 4*n)
    coeff = after[columns, outputs[:, None]]
    _require((coeff[:, :2] == [.5, -.5]).all() and (abs(coeff[:, 2]) == .5).all()
             and (coeff[:, 2] == coeff[:, 3]).all())
    return pair[:, 0], pair[:, 1], coeff[:, 2] > 0


def lower_lattice(data, deadline):
    """Return exact binary affine leaves, a selector and a list of extrema."""
    import onnx

    model = onnx.load_model_from_string(data)
    g = model.graph
    _require(model.ir_version == 7 and [(v.domain, v.version) for v in model.opset_import] == [("", 13)]
             and not model.functions and not model.training_info and not g.sparse_initializer
             and not g.quantization_annotation and len(g.input) == len(g.output) == 1
             and len(g.node) >= 9 and (len(g.node) - 4) % 5 == 0)
    for arg, width in ((g.input[0], 2), (g.output[0], 1)):
        tt = arg.type.tensor_type
        dims = tt.shape.dim
        _require(tt.elem_type == onnx.TensorProto.FLOAT and len(dims) == 2
                 and (not dims[0].HasField("dim_value") or dims[0].dim_value == 1)
                 and dims[1].dim_value == width)
    initializers = {x.name: x for x in g.initializer}
    current = g.input[0].name
    _require(current and current not in initializers and len(initializers) == len(g.initializer))
    names = set(initializers) | {current}
    nodes = iter(g.node)

    def step(op):
        nonlocal current
        if monotonic() >= deadline:
            raise TimeoutError
        node = next(nodes)
        _require(node.op_type == op and not node.domain and not node.attribute
                 and not getattr(node, "overload", "")
                 and len(node.input) == (1 if op == "Relu" else 2) and node.input[0] == current
                 and len(node.output) == 1 and node.output[0] and node.output[0] not in names)
        current = node.output[0]
        names.add(current)
        if op != "Relu":
            param = initializers[node.input[1]]
            _require(not param.external_data and param.data_location == onnx.TensorProto.DEFAULT
                     and param.data_type == onnx.TensorProto.FLOAT and param.raw_data
                     and not param.HasField("segment") and all(d > 0 for d in param.dims)
                     and not any((param.float_data, param.double_data, param.int32_data,
                                  param.int64_data, param.uint64_data, param.string_data)))
            x = onnx.numpy_helper.to_array(param)
            _require(x.dtype == np.float32 and x.size > 0)
            return x

    width = 2

    def dense(*, first=False):
        nonlocal width
        w, b = step("MatMul"), step("Add")
        _require(w.ndim == 2 and w.shape[0] == width and b.shape == (w.shape[1],))
        width = w.shape[1]
        if first:
            leaves = np.vstack((w, b))
            bits = _nonzero(leaves)
            _require(np.isfinite(leaves).all() and ((bits == 0) | (bits >= 2**24)).all())
            return leaves.T
        _require(not _nonzero(b).any())
        return w

    affine = dense(first=True)
    selector = dense()
    active = selector.argmax(axis=0)
    _require(np.count_nonzero(_nonzero(selector)) == width
             and (selector[active, np.arange(width)] == 1).all())
    banks = []
    for _ in range((len(g.node) - 4) // 5):
        before = dense()
        step("Relu")
        banks.append(_pairs(before, dense()))
    _require(width == 1 and current == g.output[0].name)
    return affine, active, banks
