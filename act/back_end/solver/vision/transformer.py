"""Parameters for a non-overlapping patch encoder with mean pooling.

Each block applies frozen batch normalization, multi-head self-attention and a
residual sum, then a second such normalization, a two-layer ReLU MLP and a
residual sum. The classifier acts on the normalized token mean. These are the
equations consumed by both implementations. No inference about an external
graph, sampling result or certificate is made here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from act.back_end.layer_util import AttentionLayout
from act.back_end.interval_arithmetic import Ball


# Independent replay must exceed this strict margin for every rival.
VIT_GUARD = 1e-5
# Defaults for the historical standalone operators. Encoders supply their
# actual multiplier, including in all lifted quadratic error terms.
DEFAULT_SCORE_SCALE = .25
CANDIDATE_SIGN_GUARD = 1e-10
MAX_FACE_REDUCTIONS = 12


class Projection(NamedTuple):
    """Right multiplication by weight, then addition of bias."""
    weight: torch.Tensor | Ball
    bias: torch.Tensor | Ball


class Normalization(NamedTuple):
    weight: torch.Tensor | Ball
    bias: torch.Tensor | Ball
    mean: torch.Tensor | Ball
    variance: torch.Tensor | Ball

    @classmethod
    def resolve(cls, norm, tensors):
        """Accept the historical prefix argument to norm() and _scale()."""
        if isinstance(norm, str):
            return cls(*(tensors[norm + key] for key in
                         ("weight", "bias", "running_mean", "running_var")))
        return norm


class EncoderBlock(NamedTuple):
    attention_norm: Normalization
    query: Projection
    key: Projection
    value: Projection
    output: Projection
    mlp_norm: Normalization
    expand: Projection
    reduce: Projection

    @property
    def qkv(self):
        return self.query, self.key, self.value


@dataclass(frozen=True)
class PatchEncoder:
    image_shape: tuple[int, int, int, int]
    layout: AttentionLayout
    score_scale: float
    epsilon: float
    patch_weight: torch.Tensor | Ball  # [width, channels, side, side]
    patch_bias: torch.Tensor | Ball
    cls_token: torch.Tensor | Ball
    positions: torch.Tensor | Ball
    blocks: tuple[EncoderBlock, ...]
    final_norm: Normalization
    classifier: torch.Tensor | Ball  # [classes, width]
    bias: torch.Tensor | Ball

    @property
    def patch_size(self):
        return self.patch_weight.shape[-1]

    @property
    def patch_shape(self):
        return self.layout.tokens - 1, math.prod(self.patch_weight.shape[1:])

    @property
    def gate_shape(self):
        """Split coordinates use (block, token, feed-forward channel) order."""
        return len(self.blocks), self.layout.tokens, self.blocks[0].expand.bias.shape[0]

    @property
    def tight(self):
        # Projected value generators scale quadratically with token count.
        # Larger sequences use the face search and its independent adjoints.
        return self.layout.tokens <= 5

    def unfold(self, image):
        return F.unfold(image, self.patch_size, stride=self.patch_size).transpose(1, 2)

    def fold(self, patches):
        return F.fold(patches.transpose(1, 2), self.image_shape[-2:],
                      self.patch_size, stride=self.patch_size)

    def intervals(self):
        """Wrap the original tensors, never rounded candidate coefficients."""
        def enclose(group):
            return type(group)(*(Ball(value) for value in group))

        return replace(
            self, patch_weight=Ball(self.patch_weight), patch_bias=Ball(self.patch_bias),
            cls_token=Ball(self.cls_token), positions=Ball(self.positions),
            blocks=tuple(EncoderBlock(*(enclose(group) for group in block))
                         for block in self.blocks),
            final_norm=enclose(self.final_norm), classifier=Ball(self.classifier),
            bias=Ball(self.bias),
        )

    def validate(self):
        """Check all parameter layouts before allocating any bound tensors."""
        if (len(self.image_shape) != 4 or self.image_shape[0] != 1
                or any(type(i) is not int or i <= 0 for i in self.image_shape)
                or not self.blocks or not isinstance(self.patch_weight, torch.Tensor)
                or self.patch_weight.ndim != 4 or self.patch_size <= 0):
            raise ValueError("expected a single image and nonempty patch encoder")
        _, channels, height, width = self.image_shape
        side = self.patch_size
        if (height % side or width % side
                or (height // side) * (width // side) + 1 != self.layout.tokens):
            raise ValueError("non-overlapping patches must tile the complete image")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
               for v in (self.score_scale, self.epsilon)):
            raise ValueError("expected positive finite attention scale and epsilon")
        dim = self.layout.width
        checks = []

        def check(x, shape):
            if (not isinstance(x, torch.Tensor) or x.dtype != torch.float64
                    or x.device != self.patch_weight.device or tuple(x.shape) != shape):
                raise ValueError(f"expected float64 parameter of shape {shape} on the model device")
            checks.append(torch.isfinite(x).all())

        def normalization(norm):
            for component in norm:
                check(component, (dim,))
            checks.append((norm.variance >= 0).all())

        check(self.patch_weight, (dim, channels, side, side))
        check(self.patch_bias, (dim,))
        check(self.cls_token, (dim,))
        check(self.positions, (self.layout.tokens, dim))
        if (not isinstance(self.classifier, torch.Tensor)
                or self.classifier.ndim != 2 or self.classifier.shape[0] < 2):
            raise ValueError("expected a classification head")
        classes = self.classifier.shape[0]
        check(self.classifier, (classes, dim))
        check(self.bias, (classes,))
        normalization(self.final_norm)
        if self.blocks[0].expand.bias.ndim != 1 or self.gate_shape[-1] <= 0:
            raise ValueError("invalid feed-forward width")
        hidden = self.gate_shape[-1]
        for block in self.blocks:
            normalization(block.attention_norm)
            normalization(block.mlp_norm)
            for projection in (*block.qkv, block.output):
                check(projection.weight, (dim, dim))
                check(projection.bias, (dim,))
            check(block.expand.weight, (dim, hidden))
            check(block.expand.bias, (hidden,))
            check(block.reduce.weight, (hidden, dim))
            check(block.reduce.bias, (dim,))
        if not bool(torch.stack(checks).all()):
            raise ValueError("nonfinite parameters or negative normalization variance")
