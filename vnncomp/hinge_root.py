"""Check both ONNX edges and the original output inequality before a hinge cover."""
import logging
from pathlib import Path

import torch

from act.back_end.interval_arithmetic import Ball, _next
from act.back_end.solver.hinge_cover import certify_margin
from vnncomp.witness_check import original_property
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)


def _read(graph, device):
    import onnx
    (x,), (y,) = graph.input, graph.output
    def width(value):
        t = value.type.tensor_type
        dims = t.shape.dim
        if (t.elem_type != onnx.TensorProto.FLOAT or len(dims) != 2
                or (dims[0].HasField("dim_value") and dims[0].dim_value != 1)):
            raise ValueError("expected a single feature vector")
        return dims[1].dim_value

    n, size = width(x), width(y)
    if not 1 <= n <= 256 or size != 2 or graph.sparse_initializer or len(graph.node) != 5:
        raise ValueError("unsupported classifier")
    params = {}
    for tensor in graph.initializer:
        if (tensor.data_type != onnx.TensorProto.FLOAT or tensor.external_data
                or tensor.name in params or tensor.name == x.name):
            raise ValueError("unsupported parameter")
        params[tensor.name] = torch.tensor(onnx.numpy_helper.to_array(tensor).copy(),
                                           dtype=torch.float64, device=device)
    tip, layers = x.name, []
    for node, op in zip(graph.node, ("MatMul", "Add", "Relu", "MatMul", "Add"), strict=True):
        if (node.op_type != op or node.domain or node.attribute or len(node.output) != 1
                or len(node.input) != (1 if op == "Relu" else 2) or node.input[0] != tip):
            raise ValueError("unexpected op or dataflow")
        if op != "Relu":
            layers.append(params.pop(node.input[1]))
        tip = node.output[0]
    w, b, v, bias = layers
    if (tip != y.name or params or b.ndim != 1 or not 1 <= len(b) <= 2048
            or w.shape != (n,len(b)) or v.shape != (len(b),size) or bias.shape != (size,)
            or any(not z.isfinite().all() for z in layers)):
        raise ValueError("invalid layer dimensions or values")
    return layers


def prove_hinge(model, spec, device, deadline):
    import onnx
    from google.protobuf.message import DecodeError
    try:
        graph = onnx.load_model_from_string(Path(model).read_bytes())
        onnx.checker.check_model(graph)
        if (graph.functions or graph.training_info or
                [item.version for item in graph.opset_import if not item.domain] != [13]):
            return False
        layers = _read(graph.graph, device)
        prop = original_property(Path(spec).read_text(), ("X","float32",(1,len(layers[0]))),
                                 ("Y","float32",(1,2)))
        (expr,) = prop.assertions
        if expr in (("<=", "Y_0", "Y_1"), (">=", "Y_1", "Y_0")):
            keep = 0
        elif expr in (("<=", "Y_1", "Y_0"), (">=", "Y_0", "Y_1")):
            keep = 1
        else:
            return False
        def endpoint(values, direction):
            x = torch.tensor([float(x) for x in values], dtype=torch.float64, device=device)
            outer = torch.minimum if direction < 0 else torch.maximum
            return outer(_next(x, direction), x.float().double())
        lo, hi = endpoint(prop.lb, -1), endpoint(prop.ub, 1)
        if not (lo.isfinite() & hi.isfinite() & (lo <= hi)).all():
            return False
        attempt("prove_hinge", "recognition", "recognized", "single hidden ReLU layer and score comparison")
        return certify_margin(Ball.endpoints(lo,hi), layers, keep, 1-keep, deadline)
    except (ArithmeticError, TypeError, ValueError, LookupError, RuntimeError, OSError,
            DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_hinge", "adapter", "failed", type(exc).__name__)
        log.info("[hinge-cover] no certificate (%s)", exc)
        return False
