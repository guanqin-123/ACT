"""Replay one packed ACT candidate for ordered, dense multi-input boxes.

This path can validate a concrete input only. Decimal interval endpoints are
read from the original text, never the solver's rounded binary64 bounds.
"""

import io
import math
import operator
import re
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from act.front_end.vnnlib_loader.dense_box import _ROW, _parse_dense
from act.front_end.vnnlib_loader.vnnlib_parser import _extract_vnnlib_2_decl

_COMPARE = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


@lru_cache(maxsize=8192)
def _interval(lower, upper):
    """Return exactly representable inner endpoints, including singleton boxes."""
    lo, hi = Decimal(lower), Decimal(upper)
    a, b = np.float32(float(lo)), np.float32(float(hi))
    if float(a) < lo:
        a = np.nextafter(a, np.float32(math.inf))
    if float(b) > hi:
        b = np.nextafter(b, np.float32(-math.inf))
    if not math.isfinite(a) or not math.isfinite(b) or not (lo <= float(a) <= float(b) <= hi):
        raise ValueError("dense input box has no representable float32 point")
    return a, b


def dense_predicate(spec):
    """Read the direction for proposals. The writer rechecks the entire property."""
    dense = _parse_dense(Path(spec).read_text())
    if dense is None:
        return None
    match = re.fullmatch(r"\(assert \((<=|>=|<|>) \S+ (\S+)\)\)", dense.reduced.splitlines()[-1])
    if match is None:
        return None
    op, threshold = _COMPARE[match[1]], Decimal(match[2])
    return match[1].startswith(">"), lambda value: (math.isfinite(value)
                                                   and op(Decimal.from_float(float(value)), threshold))


def _read_box(spec):
    text = Path(spec).read_text()
    # The same narrow grammar is also used for small test cases. It checks
    # every coordinate, variable name, duplicate, and trailing assertion.
    dense = _parse_dense(text)
    if dense is None:
        raise ValueError("expected ordered paired bounds and one scalar output assertion")
    header = dense.reduced.splitlines()
    inputs = tuple(_extract_vnnlib_2_decl(line, 'input') for line in header[2:-3])
    output = _extract_vnnlib_2_decl(header[-3], 'output')
    if len(inputs) < 2 or any(len(shape) < 2 or shape[0] != 1 for _, _, shape in inputs):
        raise ValueError("expected multiple row-major inputs with batch size one")
    if any(dtype not in ('real', 'float32') for _, dtype, _ in (*inputs, output)):
        raise ValueError("unsupported dense tensor dtype")
    comparison = re.fullmatch(r"\(assert \((<=|>=|<|>) \S+ (\S+)\)\)", header[-1])
    if not comparison or not math.isfinite(float(comparison[2])):
        raise ValueError("expected finite output bound")
    # Do not allocate millions of Decimal objects at once. The original
    # immutable text is identical to the one whose ordering was checked.
    lines = (line for raw in io.StringIO(text) if (line := raw.partition(';')[0].strip()))
    for expected in header[:-1]:
        if next(lines, None) != expected:
            raise ValueError("dense header mismatch")
    limits = np.empty((len(dense.bounds), 2), dtype=np.float32)
    for i in range(len(limits)):
        row = _ROW.fullmatch(next(lines, ''))
        if row is None:
            raise ValueError("invalid dense bound")
        limits[i] = _interval(row[2], row[3])
    if next(lines, None) != header[-1] or next(lines, None) is not None:
        raise ValueError("unexpected dense assertions")
    return inputs, output, limits, _COMPARE[comparison[1]], Decimal(comparison[2])


def _original(onnx, inputs, output):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    nodes = session.get_inputs()
    target, = session.get_outputs()
    if session.get_providers() != ["CPUExecutionProvider"] or len(nodes) != len(inputs):
        raise ValueError("expected CPU ONNX replay with one tensor per declared input")
    for node, (_, _, shape) in zip((*nodes, target), (*inputs, output), strict=True):
        dims = node.shape
        if (node.type != "tensor(float)" or not dims or len(dims) != len(shape)
                or tuple(dims[1:]) != shape[1:] or (isinstance(dims[0], int) and dims[0] != 1)):
            raise ValueError(f"ONNX type or shape mismatch for {node.name}")

    def predict(tensors):
        # ACT packs by graph input position. Original ONNX names need not
        # match the VNN-LIB names or be in lexical order.
        feeds = {node.name: arr for node, arr in zip(nodes, tensors, strict=True)}
        result, = session.run(None, feeds)
        if tuple(result.shape) != output[2] or not np.isfinite(result).all():
            raise ValueError("invalid scalar ONNX result")
        return result.item()

    return predict


def _header(decl):
    name, dtype, shape = decl
    return f"{name} {dtype} [{','.join(map(str, shape))}]"


@lru_cache(maxsize=16384)
def _nonzero_decimal(value: float) -> str:
    return str(Decimal.from_float(value))


def _exact_text(value):
    x = float(value)
    # Video inputs reuse a small color palette. Preserve negative zero.
    return _nonzero_decimal(x) if x else str(Decimal.from_float(x))


def _write(path, decls, values):
    with path.open('w') as stream:
        print("sat", file=stream)
        for decl, arr in zip(decls, values, strict=True):
            print(_header(decl), file=stream)
            for item in arr.ravel():
                stream.write(_exact_text(item) + "\n")


def _readback(path, decls):
    arrays = []
    with path.open() as stream:
        if stream.readline().strip() != 'sat':
            raise ValueError("missing dense SAT token")
        for decl in decls:
            if stream.readline().strip() != _header(decl):
                raise ValueError("invalid dense witness header")
            arr = np.empty(math.prod(decl[2]), dtype=np.float32)
            for i in range(arr.size):
                word = stream.readline().strip()
                value = float(word)
                arr[i] = value
                # Require the exact decimal expansion of the float32 passed
                # to ORT, so both interpretations obey the same inequalities.
                if not math.isfinite(value) or word != _exact_text(arr[i]):
                    raise ValueError("dense assignment differs from its float32 representation")
            arrays.append(arr.reshape(decl[2]))
        if stream.read().strip():
            raise ValueError("trailing dense witness data")
    return arrays


def write_dense_witness(draft, onnx, spec, x, input_dim, raw_forward):
    """Write a draft only for the caller to promote after all checks succeed."""
    inputs, output, limits, compare, threshold = _read_box(spec)
    width = len(limits)
    if input_dim != width or tuple(x.shape) not in ((width,), (1, width)):
        raise ValueError("expected exactly one complete packed input")
    original = x.detach().cpu().double().numpy().ravel()
    candidate = np.clip(original.astype(np.float32), limits[:, 0], limits[:, 1])
    if not np.isfinite(original).all() or np.max(np.abs(original - candidate)) > 1e-6:
        raise ValueError("nonfinite or excessive dense input adjustment")
    offsets = np.cumsum([math.prod(shape) for _, _, shape in inputs])
    tensors = [arr.reshape(shape) for arr, (_, _, shape) in
               zip(np.split(candidate, offsets[:-1]), inputs, strict=True)]
    predict = _original(onnx, inputs, output)
    y = predict(tensors)
    if not compare(Decimal.from_float(y), threshold):
        raise ValueError("original ONNX output misses the dense assertion")
    _write(draft, (*inputs, output), [*tensors, np.array([y])])
    *restored, claimed = _readback(draft, (*inputs, output))
    packed = np.concatenate([a.ravel() for a in restored])
    if (not np.array_equal(candidate, packed) or (packed < limits[:, 0]).any()
            or (packed > limits[:, 1]).any()):
        raise ValueError("dense witness outside original input bounds")
    actual = predict(restored)
    if claimed.item() != actual or not compare(Decimal.from_float(actual), threshold):
        raise ValueError("serialized dense ONNX result did not replay")
    native = raw_forward(torch.from_numpy(packed).reshape(1, -1)).detach()
    if (native.numel() != 1 or not torch.isfinite(native).all()
            or not compare(Decimal.from_float(float(native.item())), threshold)):
        raise ValueError("converted model did not confirm the dense witness")
