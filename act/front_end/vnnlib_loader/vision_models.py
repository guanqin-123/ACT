"""Bind audited visual inference programs to their actual parameters.

Graph recognition and parameter order are part of the verification contract.
Do not extend the digest list without verifying the corresponding equations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from act.util.device_manager import require_gradual_underflow

from .graph_contract import Coefficients, graph_signature

if TYPE_CHECKING:
    from act.back_end.solver.vision.transformer import PatchEncoder


VGG_INPUT_SHAPE, VGG_CLASSES = (1, 3, 224, 224), 1000
VIT_INPUT_SHAPE, VIT_CLASSES = (1, 3, 32, 32), 10
VGG_SHA = "f20805a3ecccaa88647bbab4ad011ff2412a9838485ea844de0fcbce349820b9"
# The IR 3 graph exposes all 32 initializers as inputs. Keep their exact
# values and every operator in the fallback signature. Its 138,357,544
# binary32 coefficients alone occupy more than 527 MiB.
VGG_LAYOUT = "f34290954484495e21a0f6e2feaaddc990d5bc2f3cfb6cc51d494fd8da5edc95"
VGG_MIN_BYTES, VGG_MAX_BYTES = 527 << 20, 544 << 20
_VIT8 = "9cc53b9edb35d40d70de1d816008a434c7e60b0404cf3cb38b9aefc189692883"
_VIT16 = "246326387574617a274b6f73f7f52771df1195e03c99065ce4ad18c46b8e0984"
VIT_GRAPHS = {_VIT8: (8, 3), _VIT16: (16, 2)}

# graph_signature(..., LEARNED) of each pinned program. All initializers
# are read exactly once: patch stem, CLS and positions, the six projections
# and two BatchNorms per block, final BatchNorm and classifier. Head layouts,
# scale, axes, padding and every Constant operator remain part of the hash.
VIT_LAYOUTS = {
    "0b3f77606fc61a3ba6fba6619890ae851405f2e26ffa0532142379dbe07bec00": _VIT8,
    "f2a7dc571927aa2601d996a22d8d75c908e9f5b040a7c1445f2f661ce83e4cf1": _VIT16,
    # The same programs with bijectively renumbered tensor definitions.
    "1338edb02d5b54e313fb0e07dfcd652de3e06a8e48587d7d9780e09eb2769f84": _VIT8,
    "00d8e045fff1008066128e1433a42145dc4c100af06ba84656408134ee702a6c": _VIT16,
}
VIT_MAX_BYTES = 1 << 20


def canonical_vit(raw: bytes) -> bytes:
    """Rename ordered definitions bijectively, retaining all operator input edges.

    The checked layouts have a single top-level graph. Keep input, initializer
    and node order, all Constant values, and every use of each definition.
    Swapping the inputs of two MatMuls must still change the signature.
    """
    import onnx

    model = onnx.load_model_from_string(raw)
    graph = model.graph
    definitions = [v.name for v in graph.input] + [v.name for v in graph.initializer]
    definitions.extend(name for node in graph.node for name in node.output)
    names = {name: f"t{i}" for i, name in enumerate(definitions)}
    if "" in names or len(names) != len(definitions):
        raise ValueError("non-unique ViT tensor definitions")
    try:
        for tensors in (graph.input, graph.initializer, graph.output, graph.value_info):
            for value in tensors:
                value.name = names[value.name]
        for node in graph.node:
            for edges in (node.input, node.output):
                for i, name in enumerate(edges):
                    edges[i] = names[name]
    except KeyError as exc:
        raise ValueError("missing ViT edge") from exc
    return model.SerializeToString(deterministic=True)


def vit_signature(raw: bytes) -> str:
    """Check the original graph first, before any tensor renaming."""
    if len(raw) > VIT_MAX_BYTES:
        raise ValueError("oversized ViT graph")
    signature = graph_signature(raw, Coefficients.LEARNED)
    if signature in VIT_LAYOUTS:
        return signature
    return graph_signature(canonical_vit(raw), Coefficients.LEARNED)


def _read_vgg(path: Path) -> bytes:
    if not VGG_MIN_BYTES <= path.stat().st_size <= VGG_MAX_BYTES:
        raise ValueError("unrecognized VGG model bytes")
    raw = path.read_bytes()
    if not VGG_MIN_BYTES <= len(raw) <= VGG_MAX_BYTES:
        raise ValueError("unrecognized VGG model bytes")
    return raw


def _check_vgg_layout(raw: bytes) -> None:
    if graph_signature(raw, Coefficients.FIXED) != VGG_LAYOUT:
        raise ValueError("unrecognized VGG model bytes")


@dataclass(frozen=True)
class VGGExport:
    """Remember the exact bytes admitted by a complete fixed-weight check.

    The loader rehashes its own input before using this result. Store only
    the digest between admission and replay to avoid retaining a 528 MiB blob.
    """
    path: Path
    digest: str = field(init=False)

    def __post_init__(self):
        raw = _read_vgg(self.path)
        _check_vgg_layout(raw)
        object.__setattr__(self, "digest", sha256(raw).hexdigest())


@dataclass(frozen=True)
class ViTWeights:
    digest: str
    patch_size: int
    depth: int
    tensors: dict[str, torch.Tensor]
    projections: tuple[torch.Tensor, ...]
    epsilon: float
    reference: str | None = None

    def encoder(self) -> PatchEncoder:
        """Translate the two audited layouts to named operator parameters."""
        from act.back_end.layer_util import AttentionLayout
        from act.back_end.solver.vision.transformer import (
            EncoderBlock,
            Normalization,
            PatchEncoder,
            Projection,
        )

        reference = self.digest if self.reference is None else self.reference
        if VIT_GRAPHS.get(reference) != (self.patch_size, self.depth):
            raise ValueError("unsupported ViT graph or inconsistent metadata")
        if len(self.projections) != self.depth * 6:
            raise ValueError("unexpected projections")
        w = self.tensors

        def norm(prefix):
            return Normalization.resolve(prefix, w)

        blocks = []
        for i in range(self.depth):
            a, b = f"1.{i}.0.fn.", f"1.{i}.1.fn."
            projections = [Projection(matrix, w[name]) for matrix, name in
                           zip(self.projections[6*i:6*i+6], _projection_biases(i), strict=True)]
            blocks.append(EncoderBlock(norm(a+"0.norm."), *projections[:4],
                                       norm(b+"0.norm."), *projections[4:]))
        # The listed graphs split channels into three 16-wide heads and
        # multiply QK^T by the binary32 constant 1/4 before row softmax.
        h, width = VIT_INPUT_SHAPE[-2:]
        layout = AttentionLayout((h // self.patch_size) * (width // self.patch_size) + 1, 3, 16)
        if w["2.2.weight"].shape != (VIT_CLASSES, layout.width):
            raise ValueError("ViT classifier size disagrees with declared output")
        return PatchEncoder(VIT_INPUT_SHAPE, layout, .25, self.epsilon,
                            w["0.projection.weight"], w["0.projection.bias"],
                            w["0.cls_token"], w["0.positions"], tuple(blocks),
                            norm("2.1."), w["2.2.weight"], w["2.2.bias"])


def _projection_biases(i):
    prefix = f"1.{i}."
    return tuple(prefix + part + ".bias" for part in (
        "0.fn.1.query", "0.fn.1.key", "0.fn.1.value", "0.fn.1.out", "1.fn.1.0", "1.fn.1.3",
    ))


def load_vit(model_path: str | Path, device) -> ViTWeights:
    """Hash and parse the same bytes, matching each projection by its bias edge."""
    import numpy as np
    import onnx

    require_gradual_underflow()
    path = Path(model_path)
    if path.stat().st_size > VIT_MAX_BYTES:
        raise ValueError("oversized ViT graph")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    reference = digest
    if digest not in VIT_GRAPHS:
        try:
            signature = vit_signature(raw)
        except ValueError as exc:
            raise ValueError("unsupported ViT graph") from exc
        reference = VIT_LAYOUTS.get(signature)
        if reference not in VIT_GRAPHS:
            raise ValueError("unsupported ViT graph")
    patch, depth = VIT_GRAPHS[reference]
    graph = onnx.load_model_from_string(raw).graph
    if any(t.external_data or t.data_type != onnx.TensorProto.FLOAT for t in graph.initializer):
        raise ValueError("expected embedded float32 ViT parameters")
    tensors = {
        a.name: torch.from_numpy(onnx.numpy_helper.to_array(a).astype(np.float64)).to(device)
        for a in graph.initializer
    }
    bound, projections, epsilon = _vit_parameters(graph, tensors, depth)
    return ViTWeights(digest, patch, depth, bound, projections, epsilon, reference=reference)


def _vit_parameters(graph, tensors, depth):
    """Resolve each learned parameter by its role in the checked program."""
    uses = [name for n in graph.node for name in n.input if name in tensors]
    if len(tensors) != len(graph.initializer) or sorted(uses) != sorted(tensors):
        raise ValueError("unused, duplicated or shared ViT initializer")
    # Bind by input edges of the verified operator sequence. The keys here
    # preserve the historical Python API even when every ONNX name changes.
    def nodes(op):
        return [n for n in graph.node if n.op_type == op]

    stem, = nodes("Conv")
    classifier, = nodes("Gemm")
    cls, pos = [n.input[1] for n in nodes("Add") if n.input[1] in tensors]
    bound = {
        "0.cls_token": tensors[cls], "0.positions": tensors[pos],
        "0.projection.weight": tensors[stem.input[1]], "0.projection.bias": tensors[stem.input[2]],
        "2.2.weight": tensors[classifier.input[1]], "2.2.bias": tensors[classifier.input[2]],
    }
    prefixes = [f"1.{i}.{j}.fn.0.norm." for i in range(depth) for j in range(2)] + ["2.1."]
    norms = nodes("BatchNormalization")
    for node, prefix in zip(norms, prefixes, strict=True):
        for name, edge in zip(("weight", "bias", "running_mean", "running_var"), node.input[1:], strict=True):
            bound[prefix + name] = tensors[edge]
    matrices = {n.output[0]: n.input[1] for n in nodes("MatMul") if n.input[1] in tensors}
    pairs = [(n.input[0], matrices[n.input[1]]) for n in nodes("Add")
             if n.input[0] in tensors and n.input[1] in matrices]
    names = [bias for i in range(depth) for bias in _projection_biases(i)]
    projections = []
    for name, (bias, weight) in zip(names, pairs, strict=True):
        bound[name] = tensors[bias]
        projections.append(tensors[weight])
    if len(matrices) != len(pairs) or len(bound) + len(projections) != len(tensors):
        raise ValueError("incomplete ViT parameter binding")
    # Preserve direct inspection of the exported matrix names. Never allow a
    # renamed matrix to overwrite a semantic role in the legacy dictionary.
    for name in matrices.values():
        bound.setdefault(name, tensors[name])
    epsilons = [a.f for n in norms
                for a in n.attribute if a.name == "epsilon"]
    if len(epsilons) != depth * 2 + 1 or len(set(epsilons)) != 1:
        raise ValueError("expected one common epsilon for ViT batch normalization")
    return bound, tuple(projections), epsilons[0]


@dataclass(frozen=True)
class VGGLayer:
    weight: torch.Tensor
    bias: torch.Tensor
    pool: bool = False  # fuse this layer's ReLU and following 2x2 max


@dataclass(frozen=True)
class VGG:
    layers: tuple[VGGLayer, ...]
    input_shape: tuple[int, ...] = VGG_INPUT_SHAPE


def load_vgg(model_path: str | Path | VGGExport, device, dtype=torch.float64, *, expected_digest=None) -> VGG:
    """Accept only the opset-8 inference chain used by vgg16-7.onnx."""
    import numpy as np
    import onnx

    require_gradual_underflow()
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("VGG bounds require torch.float32 or torch.float64")
    checked = isinstance(model_path, VGGExport)
    raw = _read_vgg(model_path.path if checked else Path(model_path))
    digest = sha256(raw).hexdigest()
    if ((expected_digest is not None and digest != expected_digest)
            or (checked and digest != model_path.digest)):
        raise ValueError("VGG loaded digest mismatch")
    if not checked and digest != VGG_SHA:
        _check_vgg_layout(raw)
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
            or signature(inputs[0]) != (onnx.TensorProto.FLOAT, VGG_INPUT_SHAPE)
            or signature(graph.output[0]) != (onnx.TensorProto.FLOAT, (1, VGG_CLASSES))):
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
    for width in (4096, 4096, VGG_CLASSES):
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
