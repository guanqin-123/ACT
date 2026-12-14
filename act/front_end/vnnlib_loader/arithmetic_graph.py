"""Validate a static ONNX arithmetic DAG, retaining every floating-point operation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from act.front_end.vnnlib_loader.dense_chain import embedded_array, embedded_parameters, vector_width


@dataclass(frozen=True)
class Step:
    op: str
    inputs: tuple[str, ...]
    output: str
    shape: tuple[int, ...]
    layout: tuple = ()


@dataclass(frozen=True)
class ArithmeticGraph:
    source: str
    target: str
    inputs: int
    outputs: int
    constants: dict[str, np.ndarray]
    steps: tuple[Step, ...]


def _axis(axis, rank):
    if not -rank <= axis < rank:
        raise ValueError("invalid axis")
    return axis % rank


def _layout(op, attrs, args, params, shapes, shape):
    """Validate constant roles and normalize layout axes before adding symbols."""
    fixed = tuple(a in params for a in args)
    x, *rest = args
    rank = len(shapes[x])

    def indices(name):
        data = params[name]
        if data.dtype != np.int64 or data.ndim != 1:
            raise ValueError("expected a static index vector")
        return data.tolist()

    if op == "Slice" and not attrs and fixed == (False, True, True, True, True):
        key = [slice(None)] * rank
        for start, stop, axis, step in zip(*map(indices, rest), strict=True):
            axis = _axis(axis, rank)
            if step <= 0 or key[axis] != slice(None):
                raise ValueError("expected distinct positive-stride slice axes")
            key[axis] = slice(start, stop, step)
        return tuple(key)
    if op == "Unsqueeze" and not attrs and fixed == (False, True):
        (axis,) = indices(rest[0])
        return (_axis(axis, rank + 1),)
    if op == "Gather" and attrs.keys() <= {"axis"} and fixed == (False, True):
        axis = _axis(attrs.get("axis", 0), rank)
        ids = indices(rest[0])
        if not all(-shapes[x][axis] <= i < shapes[x][axis] for i in ids):
            raise ValueError("out-of-range index")
        return (axis,)
    if op == "Transpose" and attrs.keys() <= {"perm"} and not any(fixed):
        perm = tuple(attrs.get("perm", reversed(range(rank))))
        if sorted(perm) != list(range(rank)):
            raise ValueError("invalid permutation")
        return perm
    if op == "Concat" and attrs.keys() == {"axis"} and not any(fixed):
        return (_axis(attrs["axis"], rank),)

    if any(params[a].dtype != np.float64 for a in args if a in params):
        raise ValueError("integer tensor used in arithmetic")
    if op == "Gemm" and fixed == (False, True, True):
        if (attrs.keys() - {"alpha", "beta", "transA", "transB"}
                or attrs.get("alpha", 1.) != 1. or attrs.get("beta", 1.) != 1.
                or attrs.get("transA", 0) or attrs.get("transB", 0) not in (0, 1)
                or rank != 2 or params[rest[0]].ndim != 2
                or np.broadcast_shapes(shape, params[rest[1]].shape) != shape):
            raise ValueError("unsupported Gemm layout or scale")
        return (attrs.get("transB", 0),)
    if attrs:
        raise ValueError("unsupported operator attributes")
    if op == "MatMul" and rank >= 2:
        if ((fixed == (False, True) and params[rest[0]].ndim in (1, 2))
                or (fixed == (True, False) and rank == len(shapes[rest[0]]) == 2)):
            return ()
    if op in ("Add", "Sub", "Mul") and not all(fixed):
        if np.broadcast_shapes(*(shapes[a] for a in args)) == shape:
            return ()
    if op == "Div" and fixed == (False, True):
        divisor = params[rest[0]]
        if np.broadcast_shapes(shapes[x], divisor.shape) == shape and (abs(divisor) >= 1.e-30).all():
            return ()
    if op in ("Relu", "Floor") and fixed == (False,):
        return ()
    raise ValueError(f"unsupported {op} operands")


def read_arithmetic(path) -> ArithmeticGraph:
    """Admit one static binary32 vector input/output and a bounded, typed program."""
    import onnx
    path = Path(path)
    if path.stat().st_size > 16 << 20:
        raise ValueError("arithmetic model size limit")
    model = onnx.load_model_from_string(path.read_bytes())
    g = model.graph
    (x,), (y,) = g.input, g.output
    n, m = vector_width(x), vector_width(y)
    if (n > 256 or not 1 <= len(g.node) <= 512 or len(model.opset_import) != 1
            or model.opset_import[0].version < 13
            or any(node.domain or getattr(node, "overload", "") or len(node.output) != 1
                   or not all(node.input) for node in g.node)):
        raise ValueError("unsupported arithmetic graph")
    params = embedded_parameters(model, allow_indices=True)
    for node in g.node:
        if node.op_type == "Constant":
            (value,) = node.attribute
            if value.name != "value" or not value.HasField("t"):
                raise ValueError("expected a tensor Constant")
            params[node.output[0]] = embedded_array(value.t, allow_indices=True)

    # The schema checker in embedded_parameters validates arity and SSA.
    # Require inferred shapes as well, before allocating any coefficient bank.
    inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True).graph
    shapes = {name: data.shape for name, data in params.items()}
    for value in (*inferred.input, *inferred.value_info, *inferred.output):
        if value.name in params:
            continue
        tensor = value.type.tensor_type
        dims = tuple(d.dim_value for d in tensor.shape.dim)
        if tensor.elem_type != onnx.TensorProto.FLOAT or not 1 <= len(dims) <= 4 or min(dims) < 1:
            raise ValueError("expected a static binary32 tensor")
        shapes[value.name] = dims
    steps = []
    for node in g.node:
        if node.op_type == "Constant":
            continue
        args, out = tuple(node.input), node.output[0]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        layout = _layout(node.op_type, attrs, args, params, shapes, shapes[out])
        steps.append(Step(node.op_type, args, out, shapes[out], layout))
    if not steps or y.name in params or shapes[x.name] != (1, n) or shapes[y.name] != (1, m):
        raise ValueError("arithmetic graph input or output")
    return ArithmeticGraph(x.name, y.name, n, m, params, tuple(steps))
