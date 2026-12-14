"""Validate a dense ONNX chain and the full TOP1 violation disjunction."""
from __future__ import annotations

import logging
from pathlib import Path
import re
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball
from act.back_end.solver.split_cover import prove_margin
from vnncomp.box_formula import vector_box
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def _width(tensor):
    import onnx
    ty = tensor.type.tensor_type
    dims = ty.shape.dim
    if (ty.elem_type != onnx.TensorProto.FLOAT or len(dims) != 2
            or dims[0].dim_value != 1 or not 1 <= dims[1].dim_value <= 2048):
        raise ValueError("expected one static feature vector")
    return dims[1].dim_value


def _read(net, device):
    import onnx
    onnx.checker.check_model(net)
    graph = net.graph
    if ([(o.domain, o.version) for o in net.opset_import] != [("", 20)]
            or net.functions or net.training_info or graph.sparse_initializer
            or len(graph.node) not in range(5, 16, 2)):
        raise ValueError("expected plain opset 20 classifier")
    (x,), (y,) = graph.input, graph.output
    width, classes = _width(x), _width(y)
    if not 2 <= classes <= 128:
        raise ValueError("unsupported class count")
    params = {}
    for tensor in graph.initializer:
        if (tensor.data_type != onnx.TensorProto.FLOAT or tensor.external_data
                or tensor.name in params or tensor.name == x.name):
            raise ValueError("expected unique embedded binary32 parameters")
        params[tensor.name] = tensor
    tip = x.name
    layers = []
    for i, node in enumerate(graph.node):
        op = "Gemm" if i % 2 == 0 else "Relu"
        if (node.op_type != op or node.domain or len(node.output) != 1
                or len(node.input) != (3 if op == "Gemm" else 1) or node.input[0] != tip):
            raise ValueError("unexpected op or dataflow")
        tip = node.output[0]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if op == "Relu":
            if attrs:
                raise ValueError("unsupported ReLU attributes")
            continue
        if ({"alpha": 1., "beta": 1., "transA": 0, "transB": 0} | attrs
                != {"alpha": 1., "beta": 1., "transA": 0, "transB": 1}):
            raise ValueError("expected unscaled Gemm with transposed weights")
        w, b = (params.pop(name) for name in node.input[1:])
        if (len(w.dims) != 2 or w.dims[1] != width or not 1 <= w.dims[0] <= 1024
                or list(b.dims) != [w.dims[0]]):
            raise ValueError("unexpected affine dimensions")
        width = w.dims[0]
        layers.append(tuple(torch.tensor(onnx.numpy_helper.to_array(t).copy(),
                                         dtype=torch.float64, device=device) for t in (w, b)))
    if (tip != y.name or width != classes or params
            or not all(bool(t.isfinite().all()) for pair in layers for t in pair)):
        raise ValueError("invalid graph output or weights")
    return layers


def _query(spec, n, classes, device):
    lo, hi, lines = vector_box(spec, n, classes)
    if next(lines) != "(assert (or":
        raise ValueError("expected single TOP1 disjunction")
    pairs = []
    for _ in range(classes-1):
        match = re.fullmatch(r"\(and \(>= Y\[0,(\d+)\] Y\[0,(\d+)\]\)\)", next(lines))
        if match is None:
            raise ValueError("invalid output comparison")
        pairs.append((int(match[1]), int(match[2])))
    target = pairs[0][1]
    if (not 0 <= target < classes or list(lines) != ["))"]
            or sorted(pairs) != [(j, target) for j in range(classes) if j != target]):
        raise ValueError("inconsistent rivals or trailing assertions")
    return Ball.endpoints(*(torch.tensor(v, dtype=torch.float64, device=device)
                            for v in (lo, hi))), target


def prove_split(onnx_path, vnnlib_path, device, deadline):
    if not monotonic() < deadline:
        return False
    try:
        import onnx
        path = Path(onnx_path)
        if path.stat().st_size > 16 * 1024**2:
            return False
        layers = _read(onnx.load_model_from_string(path.read_bytes()), device)
        box, target = _query(vnnlib_path, layers[0][0].shape[1], len(layers[-1][1]), device)
        # In the split topology the first affine width is doubled. A width
        # match only selects the path. _normalize must prove the pair identity.
        paired = len(layers[0][1]) == 2 * len(layers[1][1])
        attempt("prove_split", "recognition", "recognized", "Gemm classifier and TOP1 disjunction")
        return prove_margin(box, layers, target, deadline, paired=paired)
    except Exception as exc:
        attempt("prove_split", "adapter", "failed", type(exc).__name__)
        log.info("[split-root] no certificate (%s: %s)", type(exc).__name__, exc)
        return False
