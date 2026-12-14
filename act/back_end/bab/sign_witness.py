"""Candidate recovery for two binary convolution stages followed by a classifier.

The first stage has a sparse set of undecided signs. Changing one sign
affects only a small window of second-stage activations. Evaluate its
exact discrete cost in the proposed pattern, then project the improved
pattern onto the input box with a soft linear program. Neither the pattern
nor the LP provides a proof. Only a checked concrete input can be returned.
"""
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from act.back_end.core import get_topo_order
from act.back_end.layer_schema import LayerKind as K
from act.util.counterexample import validate_counterexamples


def _pattern(net):
    layers = [net.by_id[i] for i in get_topo_order(net)]
    if [layer.kind for layer in layers] != [
        K.INPUT, K.INPUT_SPEC, K.TRANSPOSE, K.CONV2D, K.TRANSPOSE, K.SIGN,
        K.BIAS, K.SIGN, K.TRANSPOSE, K.CONV2D, K.TRANSPOSE, K.RESHAPE, K.SIGN,
        K.BIAS, K.SIGN, K.DENSE, K.SOFTMAX, K.ASSERT,
    ] or any(net.preds[b.id] != [a.id] for a, b in zip(layers, layers[1:])):
        return None
    p = [layer.params for layer in layers]
    if any(tuple(p[i]["perm"]) != perm for i, perm in (
        (2, (0, 3, 1, 2)), (4, (0, 2, 3, 1)), (8, (0, 3, 1, 2)), (10, (0, 2, 3, 1))
    )):
        return None
    for i in (3, 9):
        if (p[i].get("bias") is not None or p[i].get("groups", 1) != 1
                or tuple(p[i]["stride"]) != (1, 1) or tuple(p[i]["padding"]) != (0, 0)
                or tuple(p[i]["dilation"]) != (1, 1)):
            return None
    # sign(sign(z)+c) = +1 at zero, and -1 exactly when z < 0.
    for i in (6, 13):
        c = p[i]["c"]
        if not bool(((0 < c) & (c < 1)).all()):
            return None
    if p[15].get("bias") is not None or p[16]["axis"] not in (-1, 1):
        return None
    return tuple(p[i]["weight"].detach().to(device="cpu", dtype=torch.double) for i in (3, 9, 15))


def _indices(x, kernel, locations, padding=0):
    ids = torch.arange(x.numel(), dtype=x.dtype, device=x.device).view_as(x) + 1
    columns = F.unfold(ids, kernel, padding=padding)
    return columns[0].T[locations].long().numpy() - 1


def _cost(logits, signs, weights, indices, influence):
    """Change in a single rival margin for each possible first-stage flip."""
    z = logits[indices]
    flips = (z - 2 * signs[:, None] * influence >= 0).astype(float) - (z >= 0)
    return (2 * flips * weights[indices]).sum(1)


def _choose(logits, signs, weights, indices, influence, deadline):
    # Flip disjoint windows together so their objective changes add.
    for _ in range(20):
        gain = _cost(logits, signs, weights, indices, influence)
        if gain.min() >= 0 or monotonic() >= deadline:
            return gain
        touched = np.zeros(logits.size, dtype=bool)
        for i in gain.argsort():
            if gain[i] >= 0:
                break
            active = influence[i] != 0
            ix = indices[i, active]
            if touched[ix].any():
                continue
            touched[ix] = True
            signs[i] *= -1.
            logits[ix] += 2. * signs[i] * influence[i, active]
    return _cost(logits, signs, weights, indices, influence)


def _project(signs, center, radius, indices, filters, weights, deadline):
    """Minimize weighted sign slack on the box by primal-dual iterations.

    For deviations d in [-r,r], each constraint is
    s_i (center_i + A_i d) >= 0.5 - slack_i. The positive margin helps
    preserve signs through independent serialization and ONNX replay.
    """
    coeff = signs[:, None] * filters
    rhs = .5 - center * signs
    cap = weights / max(weights.mean(), 1.e-3)
    dual = np.zeros_like(signs)
    delta = extrapolated = np.zeros_like(radius)
    for i in range(400):
        if i % 16 == 0 and monotonic() >= deadline:
            return None
        residual = rhs - (extrapolated[indices] * coeff).sum(1)
        dual = np.clip(dual + .04 * residual, 0., cap)
        step = np.bincount(indices.ravel(), (dual[:, None] * coeff).ravel(), minlength=radius.size)
        updated = np.clip(delta + .15 * step, -radius, radius)
        extrapolated, delta = 2 * updated - delta, updated
    return torch.from_numpy(delta)


@torch.no_grad()
def recover_signs(net, box, target, deadline, *, accept=None):
    if any(layer.kind == K.MAXPOOL2D for layer in net.layers):
        from act.back_end.bab.pooled_sign import recover_pooled
        return recover_pooled(net, box, target, deadline, accept=accept)
    model = _pattern(net)
    if model is None or monotonic() >= deadline:
        return None
    first, second, dense = model
    mid, radius = ((t.permute(0, 3, 1, 2).contiguous().to(device="cpu", dtype=torch.double))
                   for t in ((box.lb + box.ub) * .5, (box.ub - box.lb) * .5))
    if mid.numel() > 65536 or first.numel() + second.numel() > 1000000:
        return None
    center = F.conv2d(mid, first)
    width = F.conv2d(radius, first.abs())
    uncertain = (center < width) & (center >= -width)
    channels, row, col = uncertain[0].nonzero(as_tuple=True)
    h, w = second.shape[-2:]
    if not len(row) or center.numel() * h * w > 8000000 or len(row) > 8192:
        return None
    pre = center.ge(0).double().mul_(2.).sub_(1.)
    post = F.conv2d(pre, second)
    prediction = dense @ post.ge(0).double().mul_(2.).sub_(1.).permute(0, 2, 3, 1).flatten()
    prediction[target] = -torch.inf
    pos = row * center.size(-1) + col
    inputs = _indices(mid, first.shape[-2:], pos)
    # An affected second-stage output at (i,j) uses filter offsets in
    # reverse spatial order. Padding slots have zero influence.
    outputs = _indices(post, (h, w), pos, padding=(h-1, w-1))
    effects = second[:, channels].flip((-2, -1)).transpose(0, 1).flatten(1).numpy()
    effects[outputs < 0] = 0.
    filters = first.flatten(1)[channels].numpy()
    offset = center[uncertain].numpy()
    for rival in prediction.argsort(descending=True)[:4].tolist():
        if rival == target or monotonic() >= deadline:
            break
        weights = (dense[target] - dense[rival]).reshape(*post.shape[-2:], -1).permute(2, 0, 1).flatten()
        signs = pre[uncertain].numpy()
        costs = _choose(post.flatten().numpy().copy(), signs, weights.numpy(), outputs, effects, deadline)
        importance = (np.maximum(costs, 0.) + .01) / np.maximum(np.abs(offset) + .5 * signs * pre[uncertain].numpy(), 1.)
        delta = _project(signs, offset, radius.flatten().numpy(), inputs, filters, importance, deadline)
        if delta is None:
            break
        x = (mid + delta.view_as(mid)).permute(0, 2, 3, 1).contiguous().to(box.lb)
        x = x.clamp(box.lb, box.ub)
        if (monotonic() < deadline and bool(validate_counterexamples(net, x, box=box, tolerance=0.).all())
                and (accept is None or accept(x))):
            return x
    return None
