"""Check dense MatMul/Add classifiers before invoking the shared-input bound."""
from __future__ import annotations

import logging
from pathlib import Path
from time import monotonic

import torch

from act.back_end.solver.cora_cover import prefix_bound, second_bound
from act.back_end.solver.split_cover import prove_margin
from vnncomp.split_root import _query
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def _read(net, device):
    import onnx
    onnx.checker.check_model(net)
    graph = net.graph
    if ([(o.domain, o.version) for o in net.opset_import] != [("", 8)]
            or net.functions or net.training_info or graph.sparse_initializer
            or len(graph.node) not in range(8, 30, 3)):
        raise ValueError("expected a dense ReLU chain")

    def features(tensor):
        ty = tensor.type.tensor_type
        dims = ty.shape.dim
        if (ty.elem_type != onnx.TensorProto.FLOAT or len(dims) != 2
                or not (dims[0].dim_value == 1 or dims[0].dim_param)
                or not 1 <= dims[1].dim_value <= 2048):
            raise ValueError("invalid singleton feature shape")
        return dims[1].dim_value

    (x,), (y,) = graph.input, graph.output
    width, classes = features(x), features(y)
    if not 2 <= classes <= 128:
        raise ValueError("unsupported output width")
    params = {}
    for tensor in graph.initializer:
        if (tensor.data_type != onnx.TensorProto.FLOAT or tensor.external_data
                or tensor.name == x.name or tensor.name in params):
            raise ValueError("invalid embedded tensor")
        params[tensor.name] = tensor
    tip = x.name
    layers = []
    for i, node in enumerate(graph.node):
        op = ("MatMul", "Add", "Relu")[i % 3]
        if (node.op_type != op or node.domain or node.attribute
                or len(node.input) != (1 if op == "Relu" else 2)
                or node.input[0] != tip or len(node.output) != 1):
            raise ValueError("unsupported graph edge or operator")
        tip = node.output[0]
        if op == "Relu":
            continue
        value = params.pop(node.input[1])
        data = torch.tensor(onnx.numpy_helper.to_array(value).copy(),
                            dtype=torch.float64, device=device)
        if op == "MatMul":
            if data.ndim != 2 or len(data) != width or not 1 <= data.shape[1] <= 1024:
                raise ValueError("invalid MatMul weight")
            weight = data.T.contiguous()
            width = len(weight)
        else:
            if data.shape != (width,):
                raise ValueError("expected vector bias")
            layers.append((weight, data))
    if (params or tip != y.name or width != classes
            or not all(bool(t.isfinite().all()) for pair in layers for t in pair)):
        raise ValueError("unsupported network or output")
    return layers


def prove_cora(onnx_path, vnnlib_path, device, deadline):
    if not monotonic() < deadline:
        return False
    try:
        import onnx
        from google.protobuf.message import DecodeError
        model = Path(onnx_path)
        if model.stat().st_size > 16 * 1024**2:
            return False
        layers = _read(onnx.load_model_from_string(model.read_bytes()), device)
        box, target = _query(vnnlib_path, layers[0][0].shape[1], len(layers[-1][1]), device)
        attempt("prove_cora", "recognition", "recognized", "MatMul/Add classifier and TOP1 disjunction")
        return prove_margin(box, layers, target, deadline, paired=False,
                            second_bound=second_bound, prefix_bound=prefix_bound)
    except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError, StopIteration,
            OSError, DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_cora", "adapter", "failed", type(exc).__name__)
        log.info("[joint-cover] no certificate (%s)", exc)
        return False
