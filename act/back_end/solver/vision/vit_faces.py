"""Monotone-face reduction and ReLU case splits for the patch-8 ViT.

A derivative with a known sign on the current box lets us restrict the search
to one face of that box. The face depends on the competing logit, so no face
can be reused across specifications. The case split tree uses the forward
relaxation of the last face and never makes a new monotonicity inference on
non-box-shaped children.
"""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F


def _radius(form):
    return form[1:].abs().sum(0)


def _fresh(radius):
    # Keep one symbol for each uncertain component. The feed-forward layers
    # have few unstable gates, so avoid carrying rows of all zeros.
    i = torch.nonzero(radius.flatten()).flatten()
    symbols = radius.new_zeros(len(i), radius.numel())
    symbols[torch.arange(len(i), device=i.device), i] = radius.flatten()[i]
    return symbols.view(len(i), *radius.shape)


@torch.no_grad()
def _adjoint(net, tape, weights):
    """Enclose the true input derivatives, including all ReLU subgradients.

    Row 0 is the nominal adjoint, later rows multiply independent unit noise
    symbols. This preserves cancellation between the residual and both linear
    paths of a transformer block, and inside each 8x8 patch projection.
    """
    a = (weights * net._scale('2.1.'))[:, None, :].expand(-1, 17, -1) / 17
    for i in reversed(range(net.depth)):
        t = tape[i]
        m = net.mat[6*i:6*i+6]
        b = a @ m[5].T
        c, r = t['fc'], t['fr']
        mixed = c.abs() <= r
        br = _radius(b)
        low = (b[0] - br).clamp_max(0)
        high = (b[0] + br).clamp_min(0)
        b.mul_(c > r)
        b[0] += mixed * (low + high) * .5
        scale = net._scale(f'1.{i}.1.fn.0.norm.')
        a = a + (b @ m[4].T) * scale
        gate = _fresh(mixed * (high - low) * .5)
        a = torch.cat((a, (gate @ m[4].T) * scale))

        d = (a @ m[3].T).view(len(a), 17, 3, 16).transpose(1, 2)
        q, k, v, p = t['q'], t['k'], t['v'], t['p']
        rq, rk, rv, rp = t['rq'], t['rk'], t['rv'], t['rp']
        # At fixed P,V the attention score adjoint S is linear in D.
        # S_ij = .25 P_ij D_i dot (V_j - Y_i), with Y=P@V.
        dv = d @ v.transpose(-1, -2)
        dv = dv - (dv*p).sum(-1, keepdim=True)
        ds = .25 * p * dv
        du = d[0].abs() + _radius(d)
        su = ds[0].abs() + _radius(ds)
        # Triangle bound on S(actual)-S(nominal) for every admissible D.
        # yr covers Y(actual)-P@V over the entire current box.
        variation = du @ rv.transpose(-1, -2) + (du * t['yr']).sum(-1, keepdim=True)
        es = .25 * (rp * (dv[0].abs() + _radius(dv)) + (p + rp) * variation)
        projections = (
            (ds @ k, es @ k.abs() + (su + es) @ rk),
            (ds.transpose(-1, -2) @ q,
             es.transpose(-1, -2) @ q.abs() + (su + es).transpose(-1, -2) @ rq),
            (p.transpose(-1, -2) @ d, rp.transpose(-1, -2) @ du),
        )
        scale = net._scale(f'1.{i}.0.fn.0.norm.')
        error = torch.zeros_like(a[0])
        for (nominal, residual), w in zip(projections, m[:3]):
            a = a + (nominal.transpose(1, 2).reshape(len(a), 17, 48) @ w.T) * scale
            error += (residual.transpose(0, 1).reshape(17, 48) @ w.T.abs()) * scale.abs()
        a = torch.cat((a, _fresh(error)))
    dx = a[:, 1:] @ net.w['0.projection.weight'].flatten(1)
    return dx[:1], _radius(dx)[None]


def _case_bound(net, tape, weights, slopes, center, radius, phases):
    """Batched lower affine bounds for an exhaustive set of ReLU phases.

    For a negative coefficient, an undecided ReLU needs its upper secant.
    On each child that secant is replaced by the corresponding exact line.
    Positive coefficients may use any global lower slope in [0,1] even on
    children. All residual bounds come from the enclosing (unsplit) face.
    """
    a = (weights * net._scale('2.1.'))[:, None, :].expand(len(phases), 17, -1) / 17
    value = center
    gaps = []
    for i in reversed(range(net.depth)):
        t = tape[i]
        m = net.mat[6*i:6*i+6]
        b = a @ m[5].T
        c, r = t['fc'], t['fr']
        lo, hi = c-r, c+r
        mixed = (lo < 0) & (hi > 0)
        secant = hi / torch.where(mixed, 2*r, 1.)
        split = phases[:, i] >= 0
        upper = torch.where(split, phases[:, i], secant)
        slope = torch.where(mixed, torch.where(b >= 0, slopes[:, i], upper), (lo >= 0).double())
        shift = torch.where(mixed & (b < 0) & ~split, -secant * lo, 0.)
        value = value + (b * (slope*c + shift - t['zc'])).sum((1, 2))
        gaps.append((-b * shift).detach())
        a = a + ((b*slope) @ m[4].T) * net._scale(f'1.{i}.1.fn.0.norm.')
        d = (a @ m[3].T).reshape(len(a), 17, 3, 16).transpose(1, 2)
        q, k, v, p = t['q'], t['k'], t['v'], t['p']
        dv = d @ v.transpose(-1, -2)
        dv = dv - (dv*p).sum(-1, keepdim=True)
        value = value - (dv.abs()*t['e']).sum((1, 2, 3)) - (d.abs()*t['err']).sum((1, 2, 3))
        ds = .25 * p * dv * t['use']
        paths = (ds @ k, ds.transpose(-1, -2) @ q, p.transpose(-1, -2) @ d)
        h = sum(z.transpose(1, 2).reshape(len(a), 17, 48) @ w.T for z, w in zip(paths, m[:3]))
        a = a + h * net._scale(f'1.{i}.0.fn.0.norm.')
    dx = a[:, 1:] @ net.w['0.projection.weight'].flatten(1)
    return value - (dx.abs()*radius).sum((1, 2)), torch.stack(gaps[::-1], 1)


@torch.enable_grad()
def _split(net, tape, weights, center, radius, best, stats, deadline, evidence=None):
    init = [((t['fc'] + t['fr']) / (2*t['fr']).clamp_min(1e-30)).clamp(0, 1) for t in tape]
    slopes = torch.stack(init)[None]
    phases = torch.full_like(slopes, -1.)
    closed = float('inf')
    if evidence is not None:
        nodes = torch.ones(1, device=slopes.device, dtype=torch.long)
    for depth in range(26):
        if time.monotonic() + .15 >= deadline:
            break
        slopes = slopes.detach().requires_grad_(True)
        opt = torch.optim.Adam([slopes], lr=.3, foreach=False)
        bounds = slopes.new_full((len(slopes),), -float('inf'))
        if evidence is not None:
            alpha = slopes.detach().clone()
        for it in range(24 if depth == 0 else 12):
            if time.monotonic() + .1 >= deadline:
                return best
            opt.zero_grad(set_to_none=True)
            lb, gaps = _case_bound(net, tape, weights, slopes, center, radius, phases)
            if evidence is not None:
                alpha = torch.where((lb.detach() > bounds)[:, None, None, None],
                                    slopes.detach(), alpha)
            bounds = torch.maximum(bounds, lb.detach())
            if bool((bounds > 1e-5).all()):
                break
            (-lb.sum()).backward()
            opt.param_groups[0]['lr'] = .35 * .88**it
            opt.step()
            with torch.no_grad():
                slopes.clamp_(0, 1)
        if not bool(torch.isfinite(bounds).all()):
            break
        if evidence is not None:
            # A split is committed only when both children have been bounded.
            # This leaves an exhaustive tree even on interruption.
            if depth:
                evidence['levels'][-1]['split'] = pending
            evidence['levels'].append(dict(ids=nodes, alpha=alpha,
                                           phases=phases.to(torch.int8), lower=bounds,
                                           split=torch.full_like(nodes, -1)))
        # The frontier plus every previously closed child covers the box.
        # Record a bound only after visiting the entire current frontier.
        best = max(best, min(closed, float(bounds.min())))
        keep = bounds <= 1e-5
        todo = int(keep.sum())
        stats['cases'].append([len(slopes), todo, best])
        if not todo or todo > 128:
            break
        if todo < len(slopes):
            closed = min(closed, float(bounds[~keep].min()))
        gain, ids = gaps[keep].flatten(1).max(1)
        if bool((gain <= 0).any()):
            break
        if evidence is not None:
            pending = torch.full_like(nodes, -1)
            pending[keep] = ids
            nodes = torch.cat((2*nodes[keep], 2*nodes[keep]+1))
        left = phases[keep]
        rows = torch.arange(todo, device=ids.device)
        left.flatten(1)[rows, ids] = 0
        right = left.clone()
        right.flatten(1)[rows, ids] = 1
        phases = torch.cat((left, right))
        slopes = slopes.detach()[keep].repeat(2, 1, 1, 1)
    return best


def refine(net, lo, hi, label, rival, deadline, *, evidence=None):
    """Return a scalar lower tensor and JSON stats for one patch-8 margin.

    Optional evidence records choices for independent interval replay. Start
    at node 1. Split index j is flattened in (block, token, unit) order. Node
    2n sets phase j=0 and node 2n+1 sets it to 1. A split of -1 marks a leaf.
    Recompute every leaf bound on the checked face with its saved alpha. The
    floating-point lower values are diagnostics only.
    """
    if (net.k != 8 or net.depth != 3 or lo.shape != (1, 3, 32, 32)
            or hi.shape != lo.shape or lo.dtype != torch.float64 or hi.dtype != lo.dtype
            or not bool((torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all())):
        raise ValueError("expected patch-8 ViT and a finite float64 input box")
    w = net.w['2.2.weight']
    weights = (w[label] - w[rival])[None]
    stats = dict(faces=[], cases=[])
    if evidence is not None:
        evidence.clear()
        evidence.update(label=int(label), rival=int(rival), faces=[], levels=[])
    best = -float('inf')
    for step in range(13):
        if time.monotonic() + .3 >= deadline:
            return lo.new_tensor(best), stats
        tape = []
        radius = (hi - lo) * .5
        z = net.forward((hi + lo) * .5, radius, tape=tape)
        diff = z[:, label] - z[:, rival]
        lower = diff[0] - diff[1:].abs().sum()
        if not bool(torch.isfinite(lower)):
            raise FloatingPointError("non-finite patch-8 bound")
        best = max(best, float(lower))
        stats['faces'].append([int((lo < hi).sum()), float(lower)])
        if evidence is not None:
            evidence['faces'].append(dict(lo=lo.detach().clone(), hi=hi.detach().clone(),
                                          lower=lower.detach()))
        if best > 1e-5:
            return lo.new_tensor(best), stats
        if step == 12 or time.monotonic() + .35 >= deadline:
            break
        c, r = _adjoint(net, tape, weights)
        base, err = net.gradient_bounds(tape, weights)
        low = torch.maximum(c - r, base - err)
        high = torch.minimum(c + r, base + err)
        if not bool((torch.isfinite(low) & torch.isfinite(high) & (low <= high + 1e-12)).all()):
            raise FloatingPointError("inconsistent ViT derivative intervals")
        def fold(v):
            return F.fold(v.transpose(1, 2), (32, 32), 8, stride=8)
        low, high = fold(low), fold(high)
        if evidence is not None:
            evidence['faces'][-1].update(grad_lo=low, grad_hi=high)
        left = torch.where(high < -1e-10, hi, lo)
        right = torch.where(low > 1e-10, lo, hi)
        if torch.equal(left, lo) and torch.equal(right, hi):
            break
        lo, hi = left, right
    patch_radius = F.unfold(radius, 8, stride=8).transpose(1, 2)
    best = _split(net, tape, weights, diff[0], patch_radius, best, stats, deadline, evidence)
    return lo.new_tensor(best), stats
