"""Bind a checked mathematical reduction to a complete ONNX graph.

The original file digest is a fast path. A structural match additionally
permits descriptive edits and, for explicitly parameterized reductions, new
finite coefficients. Keep every edge, operator, attribute, tensor name,
shape, dtype, embedded Constant, initializer order and opset in the digest.
The digest establishes the applicability of the equations only. The solver
still has to exclude the entire unsafe property with the actual weights.
"""
from __future__ import annotations

from enum import Enum
from hashlib import sha256

from act.util.device_manager import require_gradual_underflow


class Coefficients(Enum):
    FIXED = "fixed"
    LEARNED = "learned coefficients"
    TOWERS = LEARNED  # Historical name used by offline layout checks.
    PREFIX = "four affine layers"


def graph_signature(raw: bytes, policy: Coefficients) -> str:
    """Hash the exact operator program after removing only permitted fields."""
    import numpy as np
    import onnx
    from google.protobuf.message import DecodeError

    require_gradual_underflow()
    try:
        model = onnx.load_model_from_string(raw)
        graph = model.graph
        if (model.functions or model.training_info or graph.sparse_initializer
                or any(t.external_data or t.data_location == onnx.TensorProto.EXTERNAL
                       for t in graph.initializer)):
            raise ValueError("expected a self-contained inference graph")
        onnx.checker.check_model(model)
    except (DecodeError, TypeError, onnx.checker.ValidationError) as exc:
        raise ValueError("invalid ONNX model") from exc

    for field in ("producer_name", "producer_version", "doc_string"):
        model.ClearField(field)
    graph.ClearField("name")
    graph.ClearField("doc_string")
    for node in graph.node:
        # Names of tensors and operational attributes remain significant.
        node.ClearField("name")
        node.ClearField("doc_string")

    if policy is Coefficients.PREFIX:
        if len(graph.node) < 7:
            raise ValueError("incomplete affine prefix")
        prefix = [graph.node[i] for i in (0, 2, 4, 6)]
        if any(n.op_type != "Gemm" or len(n.input) != 3 for n in prefix):
            raise ValueError("expected a four-layer affine prefix")
        free = {name for n in prefix for name in n.input[1:]}
    elif policy is Coefficients.LEARNED:
        # This policy requires an audited layout where every initializer is
        # read as a learned parameter. Embedded Constant operators stay fixed.
        free = {t.name for t in graph.initializer}
    elif policy is Coefficients.FIXED:
        free = set()
    else:
        raise ValueError("unknown parameter policy")
    if any(value.name in free for value in graph.input):
        raise ValueError("a runtime input may override a learned coefficient")
    for item in graph.initializer:
        if item.name not in free:
            continue
        if (item.data_type != onnx.TensorProto.FLOAT or not item.HasField("raw_data")
                or item.HasField("segment")):
            raise ValueError("expected embedded binary32 coefficients")
        data = onnx.numpy_helper.to_array(item)
        if not np.isfinite(data).all():
            raise ValueError("nonfinite affine coefficient")
        # The consumer widens to binary64. Never silently discard tiny values
        # on machines configured to flush binary32 subnormals.
        bits = data.view(np.uint32) & 0x7fffffff
        if np.any((bits != 0) & (bits < 0x800000)):
            raise ValueError("subnormal affine coefficient")
        item.ClearField("raw_data")
        free.remove(item.name)
    if free:
        raise ValueError("missing affine coefficients")
    return sha256(model.SerializeToString(deterministic=True)).hexdigest()
