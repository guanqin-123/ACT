"""Upper bounds for linear forms on sequential affine/ReLU networks.

The optimizer selects slopes only. After each layer, independently recompute
its support with enclosing arithmetic before using it in later relaxations.
"""
import time

import torch

from act.back_end.interval_arithmetic import Ball


def _support(layers, inputs, rows, boxes, slopes, *, certify):
    a = rows
    offset = Ball(rows.new_zeros(len(rows))) if certify else 0.
    for j in reversed(range(len(layers))):
        weight, bias = layers[j]
        mult = Ball(a) if certify else a
        offset = offset + mult @ bias
        linear = mult @ weight
        if j == 0:
            if certify:
                return (offset + linear @ inputs).hi
            return offset + linear @ inputs.mid + linear.abs() @ inputs.rad
        lo, hi = boxes[j - 1]
        chord = (hi.clamp_min(0) / (hi.clamp_min(0) - lo.clamp_max(0)).clamp_min(1e-100))
        lower = torch.where(lo >= 0, 1., torch.where(hi <= 0, 0., slopes[j - 1]))
        m = linear.mid if certify else linear
        a = m.clamp_min(0) * chord + m.clamp_max(0) * lower
        if certify:
            # For any chosen a, the maximum of m*ReLU(x)-a*x occurs
            # at a box endpoint or zero. Enclose even cancellation at x=lo.
            def residual(x):
                return (linear * x.clamp_min(0) - Ball(a) * x).hi
            gap = torch.maximum(residual(lo), residual(hi)).clamp_min(0)
            offset = offset + Ball(gap).sum(1)
        else:
            offset = offset + (m.clamp_min(0) * chord * (-lo).clamp_min(0)).sum(1)


def _optimize(layers, inputs, rows, boxes, steps, deadline):
    slopes = [torch.nn.Parameter((hi > -lo).double().repeat(len(rows), 1))
              for lo, hi in boxes]
    if not slopes:
        return []
    optimizer = torch.optim.Adam(slopes, lr=.2)
    best = rows.new_full((len(rows),), float("inf"))
    chosen = [s.detach().clone() for s in slopes]
    for _ in range(steps):
        if time.monotonic() >= deadline:
            raise TimeoutError
        optimizer.zero_grad()
        upper = _support(layers, inputs, rows, boxes, slopes, certify=False)
        with torch.no_grad():
            improved = upper < best
            best = torch.minimum(best, upper)
            for saved, slope in zip(chosen, slopes):
                saved.copy_(torch.where(improved[:, None], slope, saved))
        upper.sum().backward()
        optimizer.step()
        with torch.no_grad():
            for slope in slopes:
                slope.clamp_(0, 1)
    return chosen


def directional_upper(layers, inputs: Ball, directions, deadline):
    """Bound each row of directions times the last (unrectified) affine layer."""
    if (not layers or directions.ndim != 2 or (inputs.rad < 0).any()
            or not torch.isfinite(inputs.lo).all() or not torch.isfinite(inputs.hi).all()):
        raise ValueError("invalid directional problem")
    boxes = []
    for j, (_, bias) in enumerate(layers):
        final = j == len(layers) - 1
        if final:
            rows = directions
        else:
            identity = torch.eye(len(bias), device=bias.device, dtype=bias.dtype)
            rows = torch.vstack((identity, -identity))
        prefix = layers[:j+1]
        with torch.enable_grad():
            slopes = _optimize(prefix, inputs, rows, boxes, 200 if final else 40, deadline)
        upper = _support(prefix, inputs, rows, boxes, slopes, certify=True)
        if not torch.isfinite(upper).all():
            raise ValueError("nonfinite directional support")
        if final:
            return upper
        hi, neg = upper.chunk(2)
        if (hi < -neg).any():
            raise ValueError("inverted directional bounds")
        boxes.append((-neg, hi))
