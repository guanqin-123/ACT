"""Interval replay of the patch-8 monotonicity certificate.

There are two independent notions of uncertainty. Rows 1: are zonotope
generators for variation over the input box. Each row is itself an interval
(Ball) to enclose arithmetic error. Do not substitute the Ball radius for
the sum of absolute generators.
"""
from __future__ import annotations

import torch

from .vit_interval import Ball, cat, fresh, where


def _variation(form):
    return form[1:].abs().sum(0)


@torch.no_grad()
def adjoint(net, tape, weights):
    """Return Ball center and Ball variation of each input partial derivative.

    An input has a positive derivative only if (center - variation).lo > 0,
    and a negative derivative only if (center + variation).hi < 0.
    """
    ones = weights.mid.new_ones((1, 17, 1))
    a = (weights * net._scale('2.1.'))[:, None, :] * Ball(ones) / 17
    for i in reversed(range(3)):
        t = tape[i]
        m = net.mat[6*i:6*i+6]
        b = a @ m[5].T
        c, r = t['fc'], t['fr']
        # A strict sign must be established on the full interval. Both
        # subgradients are possible at zero, including on a degenerate face.
        active = c.lo > r.hi
        inactive = c.hi < -r.hi
        mixed = ~(active | inactive)
        br = _variation(b)
        low = (b[0] - br).clamp_max(0)
        high = (b[0] + br).clamp_min(0)
        stable = b * Ball(active.to(b.mid.dtype))
        midpoint = (low + high) * .5 * Ball(mixed.to(b.mid.dtype))
        b = cat((stable[:1] + midpoint, stable[1:]))
        scale = net._scale(f'1.{i}.1.fn.0.norm.')
        a = a + (b @ m[4].T) * scale
        # Each independent generator can safely be inflated to its upper
        # radius. The unknown part of its center stays inside midpoint.
        gate = fresh(((high - low) * .5).hi.clamp_min(0) * mixed)
        if len(gate.mid):
            a = cat((a, (gate @ m[4].T) * scale))

        d = (a @ m[3].T).reshape(len(a.mid), 17, 3, 16).transpose(1, 2)
        q, k, v, p = t['q'], t['k'], t['v'], t['p']
        rq, rk, rv, rp = t['rq'], t['rk'], t['rv'], t['rp']
        # S = .25 * P * D dot (V - Y), where Y = P @ V. Carry the
        # complete nominal response to D using the same generators.
        dv = d @ v.transpose(-1, -2)
        dv = dv - (dv * p).sum(-1, keepdim=True)
        ds = p * dv * .25
        du = d[0].abs() + _variation(d)
        su = ds[0].abs() + _variation(ds)
        # Vary P, V, Y while keeping D fixed anywhere in its enclosure.
        # The first term uses nominal V,Y and the second uses actual P.
        variation = du @ rv.transpose(-1, -2) + (du * t['yr']).sum(-1, keepdim=True)
        es = (rp * (dv[0].abs() + _variation(dv)) + (p + rp) * variation) * .25
        projections = (
            (ds @ k, es @ k.abs() + (su + es) @ rk),
            (ds.transpose(-1, -2) @ q,
             es.transpose(-1, -2) @ q.abs() + (su + es).transpose(-1, -2) @ rq),
            (p.transpose(-1, -2) @ d, rp.transpose(-1, -2) @ du),
        )
        scale = net._scale(f'1.{i}.0.fn.0.norm.')
        error = None
        for (nominal, residual), w in zip(projections, m[:3]):
            a = a + (nominal.transpose(1, 2).reshape(len(a.mid), 17, 48) @ w.T) * scale
            term = (residual.transpose(0, 1).reshape(17, 48) @ w.T.abs()) * scale.abs()
            error = term if error is None else error + term
        a = cat((a, fresh(error.hi.clamp_min(0))))
    dx = a[:, 1:] @ net.w['0.projection.weight'].flatten(1)
    return dx[:1], dx[1:].abs().sum(0, keepdim=True)


@torch.no_grad()
def plain(net, tape, weights):
    """Interval adjoints with independent component errors at every projection.

    These can be intersected with the correlated adjoints. Both are enclosures
    for every subgradient over the same input face and class pair.
    """
    def product(c, cr, d, dr):
        return c @ d, cr @ (d.abs() + dr) + c.abs() @ dr

    ones = weights.mid.new_ones((1, 17, 1))
    a = (weights * net._scale('2.1.'))[:, None, :] * Ball(ones) / 17
    r = Ball(torch.zeros_like(a.mid))
    for i in reversed(range(3)):
        t = tape[i]
        m = net.mat[6*i:6*i+6]
        b, br = a @ m[5].T, r @ m[5].T.abs()
        c, radius = t['fc'], t['fr']
        active = c.lo > radius.hi
        inactive = c.hi < -radius.hi
        lower, upper = b - br, b + br
        lower = where(inactive, 0., where(active, lower, lower.clamp_max(0)))
        upper = where(inactive, 0., where(active, upper, upper.clamp_min(0)))
        scale = net._scale(f'1.{i}.1.fn.0.norm.')
        a = a + (((lower + upper) * .5) @ m[4].T) * scale
        r = r + (((upper - lower) * .5) @ m[4].T.abs()) * scale.abs()
        d = (a @ m[3].T).reshape(len(a.mid), 17, 3, 16).transpose(1, 2)
        dr = (r @ m[3].T.abs()).reshape(len(a.mid), 17, 3, 16).transpose(1, 2)
        q, k, v, p = t['q'], t['k'], t['v'], t['p']
        rq, rk, rv, rp = t['rq'], t['rk'], t['rv'], t['rp']
        delta = v[:, None] - (p @ v)[:, :, None]
        delta_r = rv[:, None] + t['yr'][:, :, None]
        dc, dd = d[:, :, :, None, :], dr[:, :, :, None, :]
        value = (dc * delta).sum(-1)
        variation = (dd * (delta.abs() + delta_r) + dc.abs() * delta_r).sum(-1)
        ds = p * value * .25
        dsr = (rp * (value.abs() + variation) + p * variation) * .25
        paths = (product(ds, dsr, k, rk),
                 product(ds.transpose(-1, -2), dsr.transpose(-1, -2), q, rq),
                 product(p.transpose(-1, -2), rp.transpose(-1, -2), d, dr))
        scale = net._scale(f'1.{i}.0.fn.0.norm.')
        for (nominal, residual), w in zip(paths, m[:3]):
            a = a + (nominal.transpose(1, 2).reshape(len(a.mid), 17, 48) @ w.T) * scale
            r = r + (residual.transpose(1, 2).reshape(len(a.mid), 17, 48) @ w.T.abs()) * scale.abs()
    w = net.w['0.projection.weight'].flatten(1)
    return a[:, 1:] @ w, r[:, 1:] @ w.abs()
