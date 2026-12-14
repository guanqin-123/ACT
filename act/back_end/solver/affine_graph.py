"""Forward affine enclosures for small arithmetic graphs.

Every value lies in c + sum_j a[j] * u[j] with |u[j]| <= 1. Both c and a
are outward binary64 intervals. Numerical and nonlinear remainders may stay
in c. A fixed symbol bank lets a remainder be promoted once and shared by
all downstream branches, even when those branches later recombine.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import prod
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball, binary32_dot_error, cat, relu_envelope


@dataclass(frozen=True)
class _Form:
    c: Ball
    a: Ball

    def spread(self):
        return self.a.abs().sum(0)

    def hull(self):
        return self.with_error(self.spread()).c

    def with_error(self, error):
        return _Form(self.c + Ball(torch.zeros_like(self.c.mid), error.hi), self.a)

    def broadcast(self, shape):
        if self.c.shape == shape:
            return self
        # Never broadcast a data dimension against the symbol axis.
        def expand(t):
            view = t.reshape(len(t), *(1,) * (len(shape) - t.ndim + 1), *t.shape[1:])
            return view.expand(-1, *shape)
        return _Form(Ball(self.c.mid.expand(shape), self.c.rad.expand(shape)),
                     Ball(expand(self.a.mid), expand(self.a.rad)))

    def product(self, other):
        # Keep the two first-order terms signed. Only the product of the
        # variations is boxed. This also covers repeated factors (squares).
        first = _Form(self.c * other.c, self.a * other.c + self.c * other.a)
        return first.with_error(self.spread() * other.spread())


def _elementwise(op, x, y, shape):
    if not isinstance(x, _Form):
        if op == "Sub":
            y, op = _Form(-y.c, -y.a), "Add"
        x, y = y, x
    x = x.broadcast(shape)
    if isinstance(y, _Form):
        y = y.broadcast(shape)
        if op == "Mul":
            z = x.product(y)
        elif op == "Sub":
            z = _Form(x.c - y.c, x.a - y.a)
        else:
            z = _Form(x.c + y.c, x.a + y.a)
    elif op in ("Add", "Sub"):
        z = _Form(x.c + (y if op == "Add" else -y), x.a)
    else:
        factor = Ball(y).reciprocal() if op == "Div" else y
        z = _Form(x.c * factor, x.a * factor)
    # One binary32 operation at this edge. The additive term also covers
    # gradual underflow. The finite magnitude check excludes overflow.
    return z.with_error(z.hull().abs() * 2.**-23 + 1.e-28)


def _linear(step, args):
    x, y, *bias = args
    if isinstance(x, _Form):
        weight = Ball(y.T if step.op == "Gemm" and step.layout[0] else y)
        c, a = x.c @ weight, x.a @ weight
        magnitude = x.hull().abs() @ weight.abs()
        width = x.c.shape[-1]
    else:
        c, a = Ball(x) @ y.c, Ball(x) @ y.a
        magnitude = Ball(x.abs()) @ y.hull().abs()
        width = x.shape[-1]
    if bias:
        c, magnitude = c + bias[0], magnitude + bias[0].abs()
    return _Form(c, a).with_error(binary32_dot_error(magnitude, width))


def _apply(step, args):
    op, x = step.op, args[0]
    if op in ("Add", "Sub", "Mul", "Div"):
        return _elementwise(op, x, args[1], step.shape)
    if op == "Relu":
        slope, excess = relu_envelope(x.hull())
        return _Form(x.c * slope + excess, x.a * slope)
    if op == "Floor":
        # Crossing an integer loses correlation, never a possible value.
        box = x.hull()
        return _Form(Ball.endpoints(box.lo.floor(), box.hi.floor()), Ball(torch.zeros_like(x.a.mid)))
    if op == "Concat":
        (axis,) = step.layout
        return _Form(cat([v.c for v in args], axis), cat([v.a for v in args], axis + 1))
    if op == "Transpose":
        return _Form(x.c.permute(*step.layout), x.a.permute(0, *(i + 1 for i in step.layout)))
    if op == "Slice":
        key = step.layout
    elif op in ("Gather", "Unsqueeze"):
        (axis,) = step.layout
        key = (slice(None),) * axis + (args[1] if op == "Gather" else None,)
    else:
        raise ValueError("unsupported arithmetic step")
    return _Form(x.c[key], x.a[(slice(None), *key)])


@torch.no_grad()
def enclose(graph, inputs: Ball, deadline: float) -> Ball:
    """Cover one whole box for real operators and ordinary IEEE binary32 execution."""
    if (inputs.shape != (graph.inputs,) or not bool(((inputs.rad >= 0)
            & (inputs.abs().hi <= 1.e30)).all())):
        raise ValueError("invalid arithmetic input box")
    size = sum(prod(s.shape) for s in graph.steps)
    symbols = min(graph.inputs + 256, (1 << 22) // size)
    if symbols < graph.inputs:
        raise ValueError("symbol capacity")
    basis = inputs.mid.new_zeros(symbols, 1, graph.inputs)
    basis[:graph.inputs, 0].diagonal().copy_(inputs.rad)
    values = {k: torch.from_numpy(t).to(inputs.device) for k, t in graph.constants.items()}
    values[graph.source] = _Form(Ball(inputs.mid[None]), Ball(basis))
    used = graph.inputs
    valid = torch.ones((), device=inputs.device, dtype=torch.bool)
    for step in graph.steps:
        if not monotonic() < deadline:
            raise TimeoutError("arithmetic enclosure expired")
        args = [values[k] for k in step.inputs]
        if step.op in ("Gemm", "MatMul"):
            value = _linear(step, args)
            end = used + value.c.mid.numel()
            if end <= symbols:
                # New identities are allocated globally, never per path.
                # Once full, the remaining radii stay in the interval term.
                noise = torch.zeros_like(value.a.mid, memory_format=torch.contiguous_format)
                noise[used:end].flatten(1).diagonal().copy_(value.c.rad.flatten())
                value = _Form(Ball(value.c.mid), value.a + noise)
                used = end
        else:
            value = _apply(step, args)
        if value.c.shape != step.shape or value.a.shape != (symbols, *step.shape):
            raise ValueError("unexpected arithmetic layout")
        valid &= (value.hull().abs().hi <= 1.e30).all()
        values[step.output] = value
    if not bool(valid):
        raise ArithmeticError("nonfinite or oversized arithmetic intermediate")
    return values[graph.target].hull()
