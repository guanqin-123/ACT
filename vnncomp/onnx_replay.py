"""Single-input ONNX replay on CPU, with exact decimal input bounds."""
import math
from decimal import Decimal
from pathlib import Path

import torch

from vnncomp.witness_check import check_witness, original_property


def _shape(actual, declared):
    """Allow singleton axes only, preserving the declared row-major order."""
    if actual is None:
        raise ValueError("unknown ONNX rank")
    shape = tuple(d if isinstance(d, int) else None for d in actual)
    if len(shape) == len(declared) and all(d is None or d == v for d, v in zip(shape, declared)):
        return declared
    if shape.count(None) > 1 or any(d is not None and d <= 0 for d in shape):
        raise ValueError("ambiguous ONNX shape")
    rest = math.prod(d for d in shape if d is not None)
    shape = tuple(math.prod(declared) // rest if d is None else d for d in shape)
    if tuple(d for d in shape if d != 1) != tuple(d for d in declared if d != 1):
        raise ValueError(f"ONNX shape {shape} disagrees with declaration {declared}")
    return shape


def cpu_session(onnx):
    """Open the unoptimized original graph with one deterministic CPU provider."""
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.log_severity_level = 3
    model = ort.InferenceSession(str(onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    if model.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("CPUExecutionProvider is required")
    return model


def original_forward(onnx, decls):
    """Return a CPU callable on the exact tensor declared in a one-network property."""
    model = cpu_session(onnx)
    input_node, = model.get_inputs()
    output_node, = model.get_outputs()
    for node, decl in zip((input_node, output_node), decls, strict=True):
        if node.type != "tensor(float)" or decl[1] not in ("float32", "real"):
            raise ValueError(f"unsupported ONNX/declaration type pair {node.type}/{decl[1]}")
    input_shape = _shape(input_node.shape, decls[0][2])

    def forward(x):
        feed = x.detach().to(device="cpu", dtype=torch.float32).reshape(input_shape)
        if not torch.isfinite(feed).all():
            raise ValueError("non-finite ONNX input")
        output, = model.run(None, {input_node.name: feed.contiguous().numpy()})
        _shape(output.shape, decls[1][2])
        result = torch.from_numpy(output).reshape(decls[1][2])
        if not torch.isfinite(result).all():
            raise ValueError("non-finite ONNX output")
        return result

    return forward


def _endpoints(bounds, lower):
    values = torch.tensor([float(v) for v in bounds], dtype=torch.float32, device="cpu")
    # Binary64 can round an original decimal to exactly the same value as the
    # binary32 endpoint. Compare the actual binary32 value to the decimal.
    outside = torch.tensor([v < b if lower else v > b
                            for v, b in zip(values.tolist(), bounds, strict=True)],
                           dtype=torch.bool, device="cpu")
    direction = torch.full_like(values, math.inf if lower else -math.inf)
    return torch.where(outside, torch.nextafter(values, direction), values)


def representable_box(prop):
    """Inward FP32 endpoints for witnesses only. Never narrow a proof box."""
    low, high = _endpoints(prop.lb, True), _endpoints(prop.ub, False)
    if not torch.isfinite(low).all() or not torch.isfinite(high).all() or (low > high).any():
        raise ValueError("no representable float32 input in the exact box")
    return low, high


def inside_box(x, spec, decls, *, prop=None):
    """Move only endpoint roundoff into a representable float32 interval."""
    prop = prop or original_property(Path(spec).read_text(), *decls)
    return adjust_candidate(x, *representable_box(prop))


def adjust_candidate(x, low, high):
    """Use cached inward endpoints when a search proposes several candidates."""
    original = x.detach().cpu().flatten()
    if original.numel() != low.numel() or not torch.isfinite(original).all():
        raise ValueError("invalid candidate input length or non-finite value")
    adjusted = original.float().clamp(low, high)
    if (original.double().sub(adjusted.double()).abs() > 1e-6).any():
        raise ValueError("input adjustment would exceed 1e-6")
    return adjusted.reshape(x.shape).to(x.device)


def exact_assignment(path, decls, x, y):
    """Spell out the actual binary tensor values, including decimal endpoints."""
    with Path(path).open("w") as stream:
        print("sat", file=stream)
        for (name, dtype, shape), tensor in zip(decls, (x, y), strict=True):
            data = tensor.detach().cpu().reshape(-1)
            if data.numel() != math.prod(shape) or not torch.isfinite(data).all():
                raise ValueError(f"invalid {name} tensor")
            print(f"{name} {dtype} [{','.join(map(str, shape))}]", file=stream)
            for value in data.double().tolist():
                print(Decimal.from_float(value), file=stream)


def replay(onnx, spec, draft, decls):
    return check_witness(draft, Path(spec), *decls, original_forward(onnx, decls),
                         box_tolerance=0., require_output_match=True)
