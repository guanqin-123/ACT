"""Floating-point attention candidates on a shared box of error symbols.

This module knows no model, ONNX names, benchmark, or verdict. A tensor has
shape [1 + errors, heads, tokens, features]. Row zero is the center. Each
other row uses the same error coordinate across Q, K and V. The caller must
align these coordinates before calling, even when row counts already match.

These operations come from the frozen ACT ViT implementation. They use
ordinary floating point. Certification requires a separate checked enclosure.
"""
import math
from typing import NamedTuple

import torch


class _ProbabilityRow(NamedTuple):
    center: torch.Tensor
    linear: torch.Tensor
    radius: torch.Tensor
    bias: torch.Tensor
    remainder: torch.Tensor
    linearized: torch.Tensor


def generator_radius(x):
    return x[1:].abs().sum(0)


def diagonal_generators(radius):
    return torch.diag(radius.flatten()).view(-1, *radius.shape)


def _ellipsoid(x):
    # Weighted Cauchy-Schwarz, with one weight per generator. For any a,
    # (sum |x_i @ a|)^2 <= a.T @ S @ a.
    g = x[1:].permute(1,2,0,3)
    weights = torch.linalg.vector_norm(g, dim=-1, keepdim=True).clamp_min(1e-25)
    return (g.transpose(-1,-2) @ (g/weights)) * weights.sum(-2, keepdim=True)


def _dot_product(q, k, rq, rk, scale, tight):
    """Return the anchor, shared linear terms and residual radius of scale Q Kᵀ."""
    kt = k[0].transpose(-1, -2)
    anchor = scale * (q[0] @ kt)
    linear = scale * (q[1:] @ kt + q[0] @ k[1:].transpose(-1, -2))
    cross = scale * (rq @ rk.transpose(-1, -2))
    if tight:
        # The Frobenius norm of Lq.T Lk dominates the spectral norm.
        sq, sk = _ellipsoid(q).flatten(2), _ellipsoid(k).flatten(2)
        tr = sq @ sk.transpose(-1, -2)
        safe = tr + 1e-12 * (sq.abs() @ sk.abs().transpose(-1, -2))
        cross = torch.minimum(cross, scale * safe.clamp_min(0).sqrt())
    return anchor, linear, cross


def _softmax(anchor, ds, cross, tight):
    """Center each row with its own probabilities, along the key axis."""
    p = torch.softmax(anchor, -1)
    dt = ds - (ds * p).sum(-1, keepdim=True)
    er = ((1 - 2*p) * cross + (p*cross).sum(-1, keepdim=True)).clamp_min(0)
    rt = dt.abs().sum(0) + er
    # t has weighted mean zero. exp(t)=1+t+R, R>=0, D=sum(p R).
    # p' - p(1+t) = p (R - (1+t)D) / (1+D).
    rem = torch.expm1(rt) - rt
    d = (p * rem).sum(-1, keepdim=True)
    e = p * (er + torch.maximum(rem + (rt-1).clamp_min(0)*d, (1+rt)*d))
    dp = p * dt
    rp = torch.minimum(dp.abs().sum(0) + e, torch.maximum(p, 1-p))
    # If the linearization is poor, fall back on absolute probability
    # intervals. A large score implies neither infinity nor a failed proof.
    low = p * (-rt).exp() / (p*rt.exp()).sum(-1, keepdim=True)
    high = (p * rt.exp()).clamp(max=1)
    basic = torch.maximum(p - low, high - p)
    rp = torch.minimum(rp, basic)
    use = (e.sum(-1, keepdim=True) < basic.sum(-1, keepdim=True))
    dp = torch.where(use, dp, 0.)
    e = torch.where(use, e, basic)
    bias = torch.zeros_like(e)
    if tight:
        # p' - p - p*dt = p*(B - E_p B), exactly, with B equal to
        # (uncentered QK cross + R - dt*D) / (1+D). Bound B before
        # projecting against values to preserve row normalization.
        a = dt.abs().sum(0)
        ehi = cross + rem
        eup = torch.maximum(ehi, (ehi+a*d)/(1+d))
        edn = torch.maximum(cross, (cross+a*d)/(1+d))
        better = use & ((eup+edn)*.5*p < e).all(-1,keepdim=True)
        # A row must switch as a unit because the centering operation couples it.
        bias = torch.where(better, p*.5*(eup-edn), 0.)
        e = torch.where(better, p*.5*(eup+edn), e)
    return _ProbabilityRow(p, dp, rp, bias, e, use), dt, er, rt


def _mix(row, v, rv):
    """Project row errors onto the centered values before adding fresh symbols."""
    p, dp, rp, bias, e, _ = row
    vc = v[0]
    # Sum of probability errors is zero. Center all value vectors at
    # their attention-weighted mean, keeping each error shared over features.
    base = p @ vc
    z = p @ v
    z[0] += bias @ vc - bias.sum(-1,keepdim=True)*base
    z[1:] += dp @ vc
    h, t, f = base.shape
    eye = torch.eye(h*t, dtype=v.dtype, device=v.device).view(h,t,1,h,t,1)
    prob = (e[...,None] * (vc[:,None] - base[:,:,None]))[:,:,:,None,None,:] * eye
    err = rp @ rv
    return z, prob.reshape(-1, h, t, f), err, base


def attention(q, k, v, *, scale: float, tight: bool = False, trace=None, tape=None):
    """Unmasked attention, including rectangular query/key sequences.

    Q and K share a feature width. V shares the key count, and may have
    another feature width. The graph supplies the positive score multiplier.
    Optional tape entries are numerical optimizer inputs only.
    """
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("expected a finite positive attention scale")
    if any(x.ndim != 4 or min(x.shape) < 1 for x in (q, k, v)):
        raise ValueError("expected [1 + errors, heads, tokens, features]")
    if (q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3]
            or q.shape[-1] != k.shape[-1]):
        raise ValueError("incompatible generator, head, key or feature dimensions")
    if not q.is_floating_point() or any(x.dtype != q.dtype or x.device != q.device for x in (k, v)):
        raise ValueError("attention forms must share floating dtype and device")

    rq, rk, rv = map(generator_radius, (q, k, v))
    anchor, ds, cross = _dot_product(q, k, rq, rk, scale, tight)
    row, dt, er, rt = _softmax(anchor, ds, cross, tight)
    del anchor, ds
    z, prob, err, base = _mix(row, v, rv)
    if tape is not None:
        if tight:
            tape.update(qgen=q[1:], kgen=k[1:], dt=dt, er=er, cross=cross, rt=rt,
                        vnoise=v[1:].permute(1, 2, 0, 3).contiguous())
        tape.update(bias=row.bias, q=q[0].clone(), k=k[0].clone(), v=v[0].clone(),
                    p=row.center, e=row.remainder, err=err, use=row.linearized,
                    rp=row.radius, rq=rq, rk=rk, rv=rv,
                    yr=generator_radius(z) + prob.abs().sum(0) + err + (z[0] - base).abs())
    if trace is not None:
        trace.append(dict(rt=float(rt.max()), e=float(row.remainder.max()),
                          rp=float(row.radius.max()), err=float(err.max()),
                          use=float(row.linearized.double().mean())))
    return torch.cat((z, prob, diagonal_generators(err)))
