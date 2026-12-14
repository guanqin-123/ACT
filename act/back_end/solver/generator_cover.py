"""Batched affine enclosures for low-dimensional convolutional generators.

Each box has its own center and directional coefficients. Nonlinear remainder
symbols are independent in each box, but share a matrix of coefficients.
The error for using a shared slope in place of a box's local slope must
itself be enclosed. This saves a copy of the large symbol matrix per box.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import time

import torch
from torch.nn import functional as F

from act.back_end.interval_arithmetic import Ball, relu_envelope

log = logging.getLogger(__name__)
# Protect sums of absolute values with binary64 gamma bounds. Convolutions
# are explicit matrices of ordinary products, without Winograd or FFT.
_U = 2.**-53
_MAX_SYMBOLS = 48000


def _guard(value, terms=1):
    return value * (1. + (4 * terms + 48) * _U) + 1.e-260


def _check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('generator proof deadline')


def _padded(t, size):
    if len(t) == size:
        return t
    result = t.new_zeros(size, *t.shape[1:])
    result[:len(t)] = t
    return result


def _conv(data, w, deadline, upsample=False):
    """Compute explicit dot products, bounding peak unfolded memory."""
    _check(deadline)
    k = w.shape[-1]
    factor = 2 if upsample else 1
    height, width = (factor * d for d in data.shape[-2:])
    if not upsample and k == 3 and height == width and width <= 2:
        # Compact the last two maps. Zero padding has no nonzero products
        # and the remaining terms still fit the original rounding allowance.
        if width == 1:
            return (data.flatten(1) @ w[:,:,1,1].T).reshape(len(data), len(w), 1, 1)
        ids = torch.arange(4, device=w.device)
        dy = (ids//2)[None,:] - (ids//2)[:,None] + 1
        dx = (ids%2)[None,:] - (ids%2)[:,None] + 1
        kernel = w[:,:,dy,dx].transpose(1,2).reshape(len(w)*4, w.shape[1]*4)
        return (data.flatten(1) @ kernel.T).reshape(len(data), len(w), 2, 2)
    batch = max(8, (1 << 25) // (height * width * w[0].numel()))
    result = data.new_empty(len(data), len(w), height, width)
    weight = w.reshape(len(w), -1)
    for start in range(0, len(data), batch):
        _check(deadline)
        x = data[start:start+batch]
        if upsample:
            x = x.repeat_interleave(2, 2).repeat_interleave(2, 3)
        columns = x.flatten(2) if k == 1 else F.unfold(x, k, padding=k//2)
        result[start:start+len(x)] = (weight @ columns).reshape(len(x), len(w), height, width)
    return result


@dataclass
class State:
    # a has entries [center, first coordinate, second coordinate].
    # Rows of z are shared across all cells. err bounds everything else.
    a: torch.Tensor
    z: torch.Tensor
    err: torch.Tensor
    support: torch.Tensor | None = None

    def transform(self, f):
        return State(torch.stack([f(x) for x in self.a]), f(self.z), f(self.err))


def _combine(a, z, error):
    return State(a.mid, z, _guard(error + a.rad.sum(0)))


class Shared:
    def __init__(self, boxes, deadline):
        self.deadline = deadline
        self.scales = boxes.mid.new_empty(len(boxes), 0)

    def noise(self, x, *, uniform=False):
        # Existing columns of scales are immutable. Adding later symbols
        # cannot affect a previously formed residual branch.
        if x.support is not None:
            return x.support
        if not len(x.z):
            return torch.zeros_like(x.err)
        flat = x.z.flatten(1)
        # A single source symbol retains the same sign across all residual
        # branches. Only here are absolute values taken for a support bound.
        # Do not duplicate a multi-gigabyte symbol bank for abs(). Every
        # output column still receives all contributions in a single product.
        cols = max(64, (1 << 25) // len(flat))
        scales = self.scales[:, :len(flat)]
        if uniform:
            # For machine-rounding allowances the coordinatewise maximum of
            # all source widths gives a safe common bound for all cells.
            scales = scales.amax(0, keepdim=True)
        radius = torch.cat([scales @ part.abs()
                            for part in flat.split(cols, dim=1)], dim=1)
        if uniform:
            return _guard(radius, len(flat)).reshape(1,*x.err.shape[1:])
        x.support = _guard(radius, len(flat)).reshape_as(x.err)
        return x.support

    def radius(self, x):
        return _guard(x.err + x.a[1:].abs().sum(0) + self.noise(x))

    def inject(self, x, rad, *, slope=None):
        """Append one independent axis per occupied coordinate.

        A value below the storage threshold remains as an interval remainder.
        The unselected entries can never be silently dropped.
        """
        flat = rad.flatten(1)
        x.support = None
        if not bool(torch.isfinite(flat).all() & (flat >= 0.).all()):
            raise ArithmeticError('nonfinite generator radius')
        ids = torch.where(flat.amax(0) > 1.e-16)[0]
        before = self.scales.shape[1]
        width = before + len(ids)
        if width > _MAX_SYMBOLS:
            raise ArithmeticError('shared symbol capacity')
        if len(ids):
            self.scales = torch.cat((self.scales, flat[:, ids]), dim=1)
            if slope is None:
                x.z = _padded(x.z, width)
            else:
                # Write the transformed prefix into its final buffer to avoid
                # a third live copy of the 32x32 feature maps.
                out = x.z.new_empty(width, *x.z.shape[1:])
                torch.mul(x.z, slope, out=out[:len(x.z)])
                out[len(x.z):].zero_()
                x.z = out
            x.z[before:].flatten(1)[torch.arange(len(ids), device=ids.device), ids] = 1.
            flat = flat.index_fill(1, ids, 0.)
        elif slope is not None:
            x.z = x.z * slope
        x.err = _guard(x.err + flat.reshape_as(x.err))
        return x

    def add(self, x, y):
        if len(x.z) < len(y.z):
            x, y = y, x
        z = x.z.clone()
        z[:len(y.z)] += y.z
        rnd = (self.noise(x,uniform=True) + self.noise(y,uniform=True)) * (4*_U)
        return _combine(Ball(x.a) + y.a, z, x.err + y.err + rnd)

    def linear(self, x, block, *, dense=False, upsample=False):
        w, b, relative = block
        if dense:
            def fn(a, weight):
                return a.reshape(len(a), w.shape[1]) @ weight.T
        else:
            def fn(a, weight):
                return _conv(a, weight, self.deadline, upsample)
        # For n terms the dot-product error is at most gamma_(2n)
        # times the absolute dot. Include spectral normalization uncertainty.
        n = w[0].numel()
        magnitude = _guard(self.noise(x,uniform=True) + x.err + x.a.abs().sum(0))
        source = _guard(x.err + magnitude * ((2*n + 8)*_U + relative))
        r = _guard(fn(source, w.abs()), n)
        a = fn(x.a.flatten(0, 1), w).reshape(len(x.a), *r.shape)
        bias = b.reshape(len(b), *([1] * (r.ndim-2)))
        a[0] += bias
        return State(a, fn(x.z, w), _guard(r + (4*_U)*a[0].abs()))

    def scale(self, x, weight, bias):
        s = self.noise(x,uniform=True)
        error = weight.abs().hi * x.err + (weight.rad + weight.mid.abs()*(4*_U))*s
        a = Ball(x.a) * weight
        result = _combine(a, x.z * weight.mid, error)
        shift = Ball(result.a[0]) + bias
        result.a[0] = shift.mid
        result.err = _guard(result.err + shift.rad)
        return result

    def relu(self, x):
        s = self.noise(x)
        r = _guard(x.err + s + x.a[1:].abs().sum(0))
        slope, excess = relu_envelope(Ball(x.a[0], r))
        shared = (slope.mean(0) >= .5).double()
        a = Ball(x.a) * slope
        shifted = Ball(a.mid[0]) + excess.mid
        a.mid[0] = shifted.mid
        error = x.err * slope + shifted.rad
        extra = excess.rad + (slope - shared).abs() * s
        return self.inject(_combine(a, x.z, error), _guard(extra), slope=shared)

    def average(self, x):
        r = _guard(x.err + (self.noise(x,uniform=True) + x.a.abs().sum(0)) * (16*_U))
        result = x.transform(lambda t: F.avg_pool2d(t, 2))
        result.err = _guard(F.avg_pool2d(r, 2))
        return result

    def maximum(self, x):
        # A local winner gives a lower bound. Compare all four affine forms
        # against that winner, cancelling shared input directions first.
        s = self.noise(x)
        best, ids = F.max_pool2d(x.a[0], 2, return_indices=True)
        _, shared = F.max_pool2d(x.a[0].mean(0, keepdim=True), 2, return_indices=True)

        def take(a, ix):
            return a.flatten(2).gather(2, ix.flatten(2).expand(len(a), -1, -1)).reshape(
                len(a), *best.shape[1:])

        a = torch.stack([take(row, ids) for row in x.a])
        z = take(x.z, shared)
        delta = Ball(x.a) - a.repeat_interleave(2, 3).repeat_interleave(2, 4)
        rem = _guard(s + x.err)
        gain = (delta[0] + delta[1:].abs().sum(0) + rem).hi
        # The winner's self-comparison is identically zero.
        gain.flatten(2).scatter_(2, ids.flatten(2), -torch.inf)
        high = _guard((F.max_pool2d(gain, 2) + take(rem, ids)).clamp_min(0.))
        mismatch = torch.where(shared == ids, 0., take(s, ids) + take(s, shared))
        excess = Ball.endpoints(torch.zeros_like(high), high)
        shift = Ball(a[0]) + excess.mid
        a[0] = shift.mid
        error = _guard(take(x.err, ids) + shift.rad)
        return self.inject(State(a, z, error), _guard(excess.rad + mismatch))

    def product(self, x, y):
        # Bilinear first variation at each center. Choose one shared reference
        # per operand for transporting existing symbols, and explicitly pay
        # for its difference from each local center.
        a, b = x.a[0], y.a[0]
        h, k = a.mean(0), b.mean(0)
        center = Ball(a) @ b
        dirs = Ball(x.a[1:]) @ b + Ball(a) @ y.a[1:]
        m = torch.cat((center.mid[None], dirs.mid))
        sx, sy = self.noise(x), self.noise(y)
        ex, ey = x.err, y.err
        # Combine like products of the two input directions before taking
        # absolute values. Each coefficient is an outward interval.
        u,v = Ball(x.a[1:]), Ball(y.a[1:])
        cross = (u[0] @ v[1] + u[1] @ v[0]).abs()
        quad = (u[0] @ v[0]).abs() + (u[1] @ v[1]).abs() + cross
        dx = _guard(sx + ex + x.a[1:].abs().sum(0))
        e = dx @ (sy + ey) + (sx + ex) @ y.a[1:].abs().sum(0) + quad.hi
        e += (a-h).abs() @ sy + sx @ (b-k).abs()
        e += ex @ b.abs() + a.abs() @ ey + center.rad + dirs.rad.sum(0)
        n = a.shape[-1]
        e += (sx @ k.abs() + h.abs() @ sy) * ((2*n+8)*_U)
        width = max(len(x.z),len(y.z))
        z = _padded(x.z @ k, width) + _padded(h @ y.z, width)
        return State(m, z, _guard(e, n))

    def softmax(self, x):
        c = x.a[0]
        u = (Ball(c) - c.amax(-1, keepdim=True)).exp()
        p = u / u.sum(-1, keepdim=True)
        ref = p.mid.mean(0)
        centered = Ball(x.a[1:]) - (p * x.a[1:]).sum(-1, keepdim=True)
        dirs = p * centered
        z = ref * (x.z - (x.z*ref).sum(-1, keepdim=True))
        noise = self.noise(x)
        r = Ball(_guard(x.err + noise))
        # h_i = score perturbation minus its p-weighted mean. Jensen gives
        # sum p_i exp(h_i) >= 1. The remaining nonnegative Taylor terms
        # are bounded elementwise by exp(H_i)-1-H_i for H_i >= |h_i|.
        # With R_i=exp(h_i)-1-h_i and D=sum p_i R_i, the deviation from
        # p_i(1+h_i) is p_i(R_i-(1+h_i)D)/(1+D). Keep the denominator in
        # the enclosure, using D >= p_i R_i for its positive term.
        h = Ball((centered.abs().sum(0) + r + (p*r).sum(-1, keepdim=True)).hi)
        rem = Ball((h.exp() - 1. - h).hi.clamp_min(0.))
        total = Ball((p*rem).sum(-1, keepdim=True).hi)
        frac = total / (1. + total)
        neg = p * (1. + h) * frac
        pos = p*rem / (1. + p*rem) + p * (h-1.).clamp_min(0.) * frac
        e = Ball(torch.maximum(neg.hi, pos.hi))
        err = Ball(x.err)
        e = e + p * (err + (p * err).sum(-1, keepdim=True))
        diff = (p - ref).abs()
        e = e + diff * (noise + (p * noise).sum(-1, keepdim=True))
        e = e + (diff * noise).sum(-1, keepdim=True) * ref
        e = e + ((4*c.shape[-1]+32)*_U) * (Ball(noise) + (Ball(ref)*noise).sum(-1, keepdim=True))*ref
        a = torch.cat((p.mid[None], dirs.mid))
        return State(a, z, _guard(e.hi + p.rad + dirs.rad.sum(0)))

    def tanh(self, x):
        # |tanh''|/2 <= 2/(3 sqrt(3)) < .4.
        u = (Ball(x.a[0])*2.).exp()
        a = (u - 1.) / (u + 1.)
        d = 1. - a.square()
        ref = d.mid.mean(0)
        dirs = d * x.a[1:]
        z = x.z * ref
        e = .4*self.radius(x).square() + (d-ref).abs().hi*self.noise(x)
        e += d.abs().hi*x.err + a.rad + dirs.rad.sum(0) + (ref.abs()*(4*_U))*self.noise(x)
        m = torch.cat((a.mid[None],dirs.mid))
        return self.inject(State(m,z,torch.zeros_like(e)), _guard(e))

    def attention(self, x, params, origin):
        """Self-attention with 2x2 pooled keys and values, NCHW layout."""
        def projection(offset, pooled):
            y = self.linear(x, params[origin + offset])
            if pooled:
                y = self.maximum(y)
            return y.transform(lambda t: t.flatten(2))

        q = projection(0, False).transform(lambda t: t.transpose(1, 2))
        k = projection(13, True)
        weights = self.softmax(self.product(q, k))
        v = projection(34, True)
        # Every exact attention row sums to 1. A shared translation of the
        # values is restored exactly once at the output, reducing the error
        # paid for independent perturbations of each probability.
        shift = v.a[0].mean(-1, keepdim=True)
        moved = Ball(v.a[0]) - shift
        v.a[0] = moved.mid
        v.err = _guard(v.err + moved.rad)
        att = self.product(v, weights.transform(lambda t: t.transpose(1, 2)))
        restored = Ball(att.a[0]) + shift
        att.a[0] = restored.mid
        att.err = _guard(att.err + restored.rad)
        del q, k, v, weights
        att = att.transform(lambda t: t.reshape(len(t), t.shape[1], *x.err.shape[-2:]))
        att = self.inject(State(att.a, att.z, torch.zeros_like(att.err)), att.err)
        out = self.linear(att, params[origin + 63])
        return self.add(x, self.scale(out, Ball(params[origin+64]), 0.))


def grid(lo, hi, axes, steps, *, powers=(1.,1.)):
    """Adjacent cells use the same stored endpoint. Include both endpoints."""
    if len(axes) != 2 or min(steps) < 1 or len(set(axes)) != 2:
        raise ValueError('expected two distinct axes')
    n = math.prod(steps)
    left, right = lo.repeat(n, 1), hi.repeat(n, 1)
    for j, i in enumerate(axes):
        fraction = torch.linspace(0., 1., steps[j]+1, device=lo.device, dtype=lo.dtype)
        # The rounded split positions can be arbitrary. The first and last
        # edges must remain the original bounds and neighbors must agree.
        edge = lo[i] + (hi[i]-lo[i]) * fraction.pow(powers[j])
        edge[0], edge[-1] = lo[i], hi[i]
        if not bool((edge[1:] >= edge[:-1]).all()):
            raise ValueError('nonmonotone cover')
        indices = torch.arange(n, device=lo.device)
        cells = indices // steps[1] if j == 0 else indices % steps[1]
        left[:, i], right[:, i] = edge[cells], edge[cells+1]
    return Ball.endpoints(left, right)


@torch.no_grad()
def enclosure(params, boxes, axes, deadline, *, trace=False):
    """Enclose every point of every input box. The graph adapter pins indices."""
    s = Shared(boxes, deadline)
    a = boxes.mid.new_zeros((3,*boxes.shape))
    a[0] = boxes.mid
    rem = boxes.rad.clone()
    for j,i in enumerate(axes):
        a[1+j,:,i] = rem[:,i]
        rem[:,i] = 0.
    x = s.inject(State(a, a.new_empty(0, boxes.shape[1]), torch.zeros_like(rem)), rem)

    def progress(idx, state):
        _check(deadline)
        if trace and idx in (44, 122, 135, 155, 183, 261, 316):
            log.info('generator node %d signals=%d symbols=%d error=%.6g radius=%.6g',
                     idx, state.err[0].numel(), len(state.z),
                     float(state.err.max()), float(s.radius(state).max()))

    x = s.linear(x, params[3], dense=True).transform(lambda t: t[:, :, None, None])
    for bn, conv, skip in ((6,12,17), (19,25,30), (32,38,43), (123,129,134), (136,142,147)):
        h = s.scale(x, *params[bn])
        h = s.relu(h)
        main = s.linear(h, params[conv], upsample=True)
        del h
        other = s.linear(x, params[skip], upsample=True)
        del x
        x = s.add(main, other)
        del main,other
        progress(skip+1,x)
        if skip == 43:
            x = s.attention(x, params, 57)
            progress(122,x)
    x = s.scale(x, *params[149])
    x = s.relu(x)
    progress(150,x)
    x = s.tanh(s.linear(x, params[154]))
    progress(155,x)
    main = s.average(s.relu(s.linear(x, params[159])))
    x = s.add(main, s.linear(s.average(x), params[168]))
    del main
    for conv, skip in ((174,180), (266,272), (280,286), (294,300)):
        x = s.relu(x)
        main = s.average(s.linear(x, params[conv]))
        other = s.average(s.linear(x, params[skip]))
        x = s.add(main, other)
        del main,other
        progress(skip+3,x)
        if skip == 180:
            x = s.attention(x, params, 196)
            progress(261,x)
    x = s.relu(x)
    x = s.relu(s.add(x, s.linear(x, params[308])))
    x = s.linear(x, params[316], dense=True)
    progress(316,x)
    logits = Ball(x.a[0],s.radius(x))
    return 1. / (1. + (-logits).exp())
