"""Root bounds for the fixed VNN-COMP VGG16 graph and one logit difference.

Forward DeepZ tracks one noise symbol per varying pixel and per ambiguous
nonlinearity. Chunks are a memory layout only; each symbol keeps its identity
through every layer. If the generator budget runs out, restart with IBP on the
entire original box. Both modes use ordinary PyTorch floating-point arithmetic,
without a directed-rounding guarantee.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F


if TYPE_CHECKING:
    from act.front_end.vnnlib_loader.vision_models import VGG


def _apply(x, w, bias=None):
    if w.ndim == 4:
        return F.conv2d(x, w, bias, padding=1)
    return F.linear(x.flatten(1), w, bias)


def _mid_radius(lo, hi):
    center = lo * .5 + hi * .5
    return center, torch.maximum(hi - center, center - lo)


def _ibp(layers, lo, hi):
    for i, layer in enumerate(layers):
        c, r = _mid_radius(lo, hi)
        c = _apply(c, layer.weight, layer.bias)
        r = _apply(r, layer.weight.abs())
        lo, hi = c - r, c + r
        if i + 1 < len(layers):
            lo, hi = lo.relu_(), hi.relu_()
            if layer.pool:
                lo, hi = F.max_pool2d(lo, 2), F.max_pool2d(hi, 2)
    return lo, hi


def _basis(radius, indices, chunk_size):
    """One fresh, independent symbol per nonzero entry, never per chunk."""
    for ix in indices.split(chunk_size):
        if ix.numel():
            chunk = radius.new_zeros((ix.numel(), *radius.shape[1:]))
            chunk.flatten(1)[torch.arange(ix.numel(), device=ix.device), ix] = radius.flatten()[ix]
            yield chunk


def _radius(chunks, center):
    result = torch.zeros_like(center)
    for chunk in chunks:
        result.add_(chunk.abs().sum(0, keepdim=True))
    return result


def _relu(center, chunks):
    radius = _radius(chunks, center)
    lo, hi = center - radius, center + radius
    mixed = (lo < 0) & (hi > 0)
    slope = torch.where(mixed, hi / (hi - lo), (lo >= 0).to(center.dtype))
    # The residual ReLU(x) - slope*x is between 0 and the larger endpoint
    # residual. Use both endpoints in case the slope rounds toward either one.
    error = torch.maximum(-lo * slope, (1 - slope) * hi).clamp_min_(0).mul_(.5)
    for chunk in chunks:
        chunk.mul_(slope)
    return center * slope + error, error


def _relu_pool(center, chunks):
    """Overapproximate max(0, x00, x01, x10, x11) with one new symbol.

    Let p be the winning affine form at the center, possibly the constant 0.
    The output is p + d with 0 <= d <= max_j sup(x_j - p), including x_j=0.
    Subtract before taking L1 norms to keep all shared noise cancellation.
    Each pooling cell consumes its own inputs, so discard losing forms in place.
    """
    best, index = F.max_pool2d(center, 2, return_indices=True)
    active = best > 0
    best.relu_()
    _, channels, h, w = best.shape
    delta = torch.zeros_like(center)
    zero_delta = torch.zeros_like(best)
    for i, chunk in enumerate(chunks):
        winner = chunk.flatten(2).gather(2, index.flatten(2).expand(len(chunk), -1, -1))
        winner = winner.view(len(chunk), channels, h, w).mul_(active)
        zero_delta.add_(winner.abs().sum(0, keepdim=True))
        diff = chunk.view(len(chunk), channels, h, 2, w, 2)
        diff.sub_(winner[:, :, :, None, :, None]).abs_()
        delta.add_(chunk.sum(0, keepdim=True))
        chunks[i] = winner
    # Pool the differences, including the constant zero contender.
    delta.add_(center)
    error = (torch.maximum(F.max_pool2d(delta, 2), zero_delta) - best).clamp_min_(0).mul_(.5)
    return best + error, error


@torch.inference_mode()
def bound(model: VGG, lo: torch.Tensor, hi: torch.Tensor, true_index: int, rival_index: int,
          *, max_generators: int = 2048, chunk_size: int = 32) -> dict:
    """Enclose logits[true_index] - logits[rival_index] for one input box."""
    final = model.layers[-1]
    n_outputs = final.weight.shape[0]
    if not (0 <= true_index < n_outputs and 0 <= rival_index < n_outputs):
        raise ValueError("class index outside VGG logits")
    if max_generators < 0 or chunk_size < 1:
        raise ValueError("invalid generator budget or chunk size")
    if (tuple(lo.shape) != model.input_shape or hi.shape != lo.shape
            or lo.dtype != final.weight.dtype or hi.dtype != lo.dtype
            or lo.device != final.weight.device or hi.device != lo.device
            or not bool((torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all())):
        raise ValueError("expected a finite ordered box matching the VGG shape, dtype and device")
    if lo.is_cuda and lo.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("disable TF32 matmul for VGG bounds")
    conv_flags = (torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
                  if lo.is_cuda else nullcontext())
    with torch.autocast(lo.device.type, enabled=False), conv_flags:
        def margin(t):
            return (t[true_index] - t[rival_index]).unsqueeze(0)
        layers = (*model.layers[:-1], replace(final, weight=margin(final.weight), bias=margin(final.bias), pool=False))
        center, radius = _mid_radius(lo, hi)
        active = torch.nonzero((lo != hi).flatten()).flatten()
        inputs = active.numel()
        reason = "dense_input" if inputs > max_generators else None
        count = 0
        if not reason:
            chunks = list(_basis(radius, active, chunk_size))
            count = inputs
            for i, layer in enumerate(layers):
                center = _apply(center, layer.weight, layer.bias)
                for j, chunk in enumerate(chunks):
                    chunks[j] = _apply(chunk, layer.weight)
                if i + 1 == len(layers):
                    radius = _radius(chunks, center)
                    lower, upper = center - radius, center + radius
                    break
                activation = _relu_pool if layer.pool else _relu
                center, error = activation(center, chunks)
                indices = torch.nonzero(error.flatten()).flatten()
                if indices.numel() + count > max_generators:
                    reason = "generator_limit"
                    break
                chunks.extend(_basis(error, indices, chunk_size))
                count += indices.numel()
        if reason:
            lower, upper = _ibp(layers, lo, hi)
    lower, upper = lower.item(), upper.item()
    if not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
        raise FloatingPointError("non-finite or inverted VGG bounds")
    return dict(lower=lower, upper=upper, method="ibp" if reason else "zonotope",
                reason=reason, input_generators=inputs, generators=0 if reason else count,
                peak_generators=count)
