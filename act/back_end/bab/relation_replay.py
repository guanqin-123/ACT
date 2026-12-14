"""Independent root certificates for ordinary Dense and ReLU chains.

The input is the explicit BOX on the original graph. Search bounds, including
intermediate bounds tightened for a particular row, never enter the proof.
CPU binary32 parameters widen exactly to binary64. Each operation in the
enclosure moves one representable number outwards, including subtractions,
products and each level of the reduction tree. Gradual underflow is required.
A nonfinite endpoint invalidates the entire attempt.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch

from act.back_end.core import Bounds, Net
from act.back_end.layer_schema import LayerKind
from act.front_end.specs import InKind


def _check_time(deadline: float) -> None:
    if not time.monotonic() < deadline:
        raise TimeoutError("relation replay deadline")


def _out(x: np.ndarray, direction: float) -> np.ndarray:
    if not np.isfinite(x).all():
        raise ArithmeticError("nonfinite relation arithmetic")
    y = np.nextafter(x, direction)
    if not np.isfinite(y).all():
        raise ArithmeticError("nonfinite relation endpoint")
    return y


def _sum(x: np.ndarray, direction: float) -> np.ndarray:
    """Explicit pairwise addition prevents an unguarded BLAS reduction."""
    while x.shape[-1] > 1:
        if x.shape[-1] % 2:
            x = np.concatenate((x, np.zeros_like(x[..., :1])), axis=-1)
        x = _out(x[..., ::2] + x[..., 1::2], direction)
    return x[..., 0]


def _support(w: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray,
             direction: float, other: np.ndarray | None = None) -> np.ndarray:
    """Bound an affine row, optionally with independent coefficients [w,other]."""
    extreme = np.minimum if direction < 0 else np.maximum
    products = extreme(w * lo, w * hi)
    if other is not None:
        products = extreme(products, extreme(other * lo, other * hi))
    return _out(b + _sum(_out(products, direction), direction), direction)


def _array(x: torch.Tensor, dtype: torch.dtype) -> np.ndarray:
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != dtype:
        raise ValueError("mixed or unsupported parameter precision")
    a = x.detach().numpy().astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ArithmeticError("nonfinite root or parameter")
    return a


def trusted_input(net: Net, box: Bounds) -> tuple[int, np.ndarray, np.ndarray]:
    """Require the query box to be the single explicit root INPUT_SPEC."""
    dtype = box.lb.dtype
    if dtype not in (torch.float32, torch.float64) or box.lb.device.type != "cpu":
        raise ValueError("unvalidated device or precision")
    # Either DAZ or FTZ would invalidate nextafter at zero or input conversion.
    for kind in (np.float32, np.float64):
        tiny = np.array(np.finfo(kind).tiny, dtype=kind)
        if not (tiny * kind(.5) * kind(2) == tiny):
            raise ArithmeticError("gradual underflow unavailable")
    inputs = [l for l in net.layers if l.kind == LayerKind.INPUT]
    specs = [l for l in net.layers if l.kind == LayerKind.INPUT_SPEC]
    if len(inputs) != 1 or len(specs) != 1:
        raise ValueError("expected a single input and spec")
    spec = specs[0]
    p = spec.params
    if (p.get("kind") != InKind.BOX or net.preds[spec.id] != [inputs[0].id]
            or spec.in_vars != inputs[0].out_vars or spec.out_vars != spec.in_vars):
        raise ValueError("expected an explicit input box")
    lo, hi = _array(p["lb"], dtype), _array(p["ub"], dtype)
    if (lo.ndim != 2 or lo.shape[0] != 1 or lo.shape != hi.shape or not lo.size
            or list(inputs[0].params.get("shape", lo.shape)) != list(lo.shape)
            or len(spec.out_vars) != lo.size or (lo > hi).any()
            or not np.array_equal(lo, _array(box.lb, dtype))
            or not np.array_equal(hi, _array(box.ub, dtype))):
        raise ValueError("query and specification boxes disagree")
    return spec.id, lo.reshape(-1), hi.reshape(-1)


@dataclass(frozen=True)
class DenseStep:
    weight: np.ndarray
    bias: np.ndarray
    inputs: tuple[np.ndarray, np.ndarray]
    preactivation: tuple[np.ndarray, np.ndarray] | None = None


def dense_prefix(net: Net, lid: int, root: tuple[int, np.ndarray, np.ndarray],
                 dtype: torch.dtype, deadline: float) -> list[DenseStep]:
    """Rebuild unconditional preactivations from the spec, in graph order."""
    source, lo, hi = root
    relu, layers, seen = lid, [], set()
    while relu != source:
        _check_time(deadline)
        if relu in seen or net.by_id[relu].kind != LayerKind.RELU:
            raise ValueError("unsupported predecessor")
        seen.add(relu)
        dense, = net.preds[relu]
        layer = net.by_id[dense]
        pred, = net.preds[dense]
        if (layer.kind != LayerKind.DENSE or layer.params.get("token_wise")
                or layer.in_vars != net.by_id[pred].out_vars
                or net.by_id[relu].in_vars != layer.out_vars
                or len(net.by_id[relu].out_vars) != len(layer.out_vars)):
            raise ValueError("unsupported Dense layout")
        layers.append(layer)
        relu = pred

    steps = []
    for layer in reversed(layers):
        _check_time(deadline)
        w = _array(layer.params["weight"], dtype)
        b = (_array(layer.params["bias"], dtype) if "bias" in layer.params
             else np.zeros(len(layer.out_vars)))
        if (layer.params.get("in_features", lo.size) != lo.size
                or layer.params.get("out_features", len(b)) != len(b)
                or any(len(layer.params.get(key) or ()) > 2
                       for key in ("input_shape", "output_shape"))):
            raise ValueError("unexpected Dense feature layout")
        if w.shape != (len(layer.out_vars), lo.size) or not w.size or b.shape != (len(w),):
            raise ValueError("inconsistent Dense dimensions")
        # The final Dense is consumed as a difference, not two separate intervals.
        if layer is layers[0]:
            steps.append(DenseStep(w, b, (lo, hi)))
            break
        lower = _support(w, b, lo, hi, -np.inf)
        upper = _support(w, b, lo, hi, np.inf)
        steps.append(DenseStep(w, b, (lo, hi), (lower, upper)))
        lo, hi = lower.clip(0, None), upper.clip(0, None)
    return steps


def _through_relu(coeff: np.ndarray, step: DenseStep) -> tuple[np.ndarray, np.ndarray]:
    """Lower-bound c*ReLU(z) by p*z+q. Only the intercept needs rounding.

    ReLU is nonnegative so the lower coefficient endpoint suffices. For c>=0
    take either tangent. For c<0 choose any finite slope p, then lower-bound
    the concave residual c*ReLU(z)-p*z at its two endpoints.
    """
    if step.preactivation is None:
        raise ValueError("missing preactivation box")
    lo, hi = step.preactivation
    crossing = (lo < 0) & (hi > 0)
    ratio = hi / np.where(crossing, hi - lo, 1.)
    slope = np.where(lo >= 0, coeff, 0.)
    slope = np.where(crossing, np.where(coeff >= 0, np.where(hi >= -lo, coeff, 0.),
                                         coeff * ratio), slope)
    left = _out(-(slope * lo), -np.inf)
    right = _out(_out(coeff - slope, -np.inf) * hi.clip(0, None), -np.inf)
    return slope, np.where(crossing & (coeff < 0), np.minimum(left, right), 0.)


def difference_lower_bounds(steps: list[DenseStep], pairs: np.ndarray,
                            deadline: float, *, backward: bool) -> np.ndarray:
    """Compute a certified lower endpoint for each requested preactivation gap."""
    _check_time(deadline)
    last = steps[-1]
    i, j = pairs.T
    d = last.weight[i] - last.weight[j]
    lower, upper = _out(d, -np.inf), _out(d, np.inf)
    offset = _out(last.bias[i] - last.bias[j], -np.inf)
    lo, hi = steps[0].inputs if backward else last.inputs
    if backward:
        for k in range(len(steps) - 2, -1, -1):
            layer = steps[k]
            p, q = _through_relu(lower, layer)
            intercept = _out(_out(p * layer.bias, -np.inf) + q, -np.inf)
            offset = _out(offset + _sum(intercept, -np.inf), -np.inf)
            # One row at a time bounds scratch space independently of the pair cap.
            left, right = [], []
            for row in p:
                _check_time(deadline)
                terms = layer.weight.T * row
                left.append(_sum(_out(terms, -np.inf), -np.inf))
                right.append(_sum(_out(terms, np.inf), np.inf))
            lower, upper = np.stack(left), np.stack(right)
    result = _support(lower, offset, lo, hi, -np.inf, upper)
    _check_time(deadline)
    return result
