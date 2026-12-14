"""Parse the exact VNN-COMP vision graphs supported by the root solvers.

Graph recognition and parameter order are part of the verification contract.
Do not extend the digest list without verifying the corresponding equations.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch


VGG_SHA = "f20805a3ecccaa88647bbab4ad011ff2412a9838485ea844de0fcbce349820b9"
VIT_GRAPHS = {
    "9cc53b9edb35d40d70de1d816008a434c7e60b0404cf3cb38b9aefc189692883": (8, 3),
    "246326387574617a274b6f73f7f52771df1195e03c99065ce4ad18c46b8e0984": (16, 2),
}


@dataclass(frozen=True)
class ViTWeights:
    digest: str
    patch_size: int
    depth: int
    tensors: dict[str, torch.Tensor]
    projections: tuple[torch.Tensor, ...]
    epsilon: float


def load_vit(model_path: str | Path, device) -> ViTWeights:
    """Hash and parse the same byte string before interpreting projection order."""
    import onnx

    raw = Path(model_path).read_bytes()
    digest = sha256(raw).hexdigest()
    if digest not in VIT_GRAPHS:
        raise ValueError("unsupported ViT graph")
    patch, depth = VIT_GRAPHS[digest]
    graph = onnx.load_model_from_string(raw).graph
    tensors = {
        a.name: torch.tensor(onnx.numpy_helper.to_array(a).copy(), device=device, dtype=torch.float64)
        for a in graph.initializer
    }
    projections = tuple(tensors[n.input[1]] for n in graph.node
                        if n.op_type == "MatMul" and n.input[1] in tensors)
    if len(projections) != depth * 6:
        raise ValueError("unexpected projections")
    epsilon = next(a.f for n in graph.node if n.op_type == "BatchNormalization"
                   for a in n.attribute if a.name == "epsilon")
    return ViTWeights(digest, patch, depth, tensors, projections, epsilon)


@dataclass(frozen=True)
class VGGLayer:
    weight: torch.Tensor
    bias: torch.Tensor
    pool: bool = False  # fuse this layer's ReLU and following 2x2 max


@dataclass(frozen=True)
class VGG:
    layers: tuple[VGGLayer, ...]
    input_shape: tuple[int, ...] = (1, 3, 224, 224)


def load_vgg(model_path: str | Path, device, dtype=torch.float64) -> VGG:
    """Accept only the opset-8 inference chain used by vgg16-7.onnx."""
    import numpy as np
    import onnx

    if dtype not in (torch.float32, torch.float64):
        raise ValueError("VGG bounds require torch.float32 or torch.float64")
    raw = Path(model_path).read_bytes()
    if sha256(raw).hexdigest() != VGG_SHA:
        raise ValueError("unrecognized VGG model bytes")
    model = onnx.load_model_from_string(raw)
    del raw
    graph = model.graph
    if ([(op.domain, op.version) for op in model.opset_import] != [("", 8)]
            or model.functions or graph.sparse_initializer or len(graph.output) != 1):
        raise ValueError("expected a single-output, standard opset-8 VGG")
    params = {tensor.name: tensor for tensor in graph.initializer}
    inputs = [x for x in graph.input if x.name not in params]

    def signature(value):
        tensor = value.type.tensor_type
        return tensor.elem_type, tuple(d.dim_value for d in tensor.shape.dim)

    if (len(params) != len(graph.initializer) or len(inputs) != 1
            or signature(inputs[0]) != (onnx.TensorProto.FLOAT, (1, 3, 224, 224))
            or signature(graph.output[0]) != (onnx.TensorProto.FLOAT, (1, 1000))):
        raise ValueError("expected float VGG image and logits")
    current = inputs[0].name
    seen = {current, *params}
    nodes = iter(graph.node)

    def take(op, attrs=None, nparams=0):
        nonlocal current
        node = next(nodes, None)
        if (node is None or node.domain or node.op_type != op
                or len(node.input) != 1 + nparams or node.input[0] != current
                or len(node.output) != 1 or not node.output[0] or node.output[0] in seen):
            raise ValueError(f"expected one sequential {op} after {current}")
        actual = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if len(actual) != len(node.attribute) or actual != (attrs or {}):
            raise ValueError(f"unsupported {op} attributes {actual}")
        current = node.output[0]
        seen.add(current)
        return node.input[1:]

    def load_param(name, shape):
        tensor = params.get(name)
        if (tensor is None or tensor.data_type != onnx.TensorProto.FLOAT
                or tuple(tensor.dims) != shape or tensor.external_data):
            raise ValueError(f"expected constant float parameter {name} of shape {shape}")
        array = onnx.numpy_helper.to_array(tensor)
        if not np.isfinite(array).all():
            raise ValueError(f"non-finite VGG parameter {name}")
        return torch.from_numpy(array.copy()).to(device=device, dtype=dtype)

    layers = []
    channels = 3
    for width, depth in ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3)):
        for i in range(depth):
            w, b = take("Conv", dict(dilations=[1, 1], group=1, kernel_shape=[3, 3],
                                     pads=[1, 1, 1, 1], strides=[1, 1]), 2)
            layers.append(VGGLayer(load_param(w, (width, channels, 3, 3)),
                                 load_param(b, (width,)), i == depth - 1))
            take("Relu")
            channels = width
        take("MaxPool", dict(kernel_shape=[2, 2], pads=[0] * 4, strides=[2, 2]))
    channels *= 7 * 7
    for width in (4096, 4096, 1000):
        take("Flatten")
        w, b = take("Gemm", dict(alpha=1., beta=1., transA=0, transB=1), 2)
        layers.append(VGGLayer(load_param(w, (width, channels)), load_param(b, (width,))))
        if width == 4096:
            take("Relu")
            take("Dropout", dict(ratio=.5))  # opset 8, inference identity
        channels = width
    if current != graph.output[0].name or next(nodes, None) is not None:
        raise ValueError("expected unmodified VGG logits")
    return VGG(tuple(layers))
