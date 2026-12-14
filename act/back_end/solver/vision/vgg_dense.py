"""Local ellipsoids for dense boxes on the checked VGG inference graph.

At each spatial site, every deviation d from the nominal activation satisfies
d d^T <= P in the positive-semidefinite order. Different sites may have any
dependence. Cauchy-Schwarz combines spatial contributions while the signed
channel transformation W P W^T preserves within-site cancellation.
"""
from __future__ import annotations

import logging
import time

import torch
import torch.nn.functional as F

from act.back_end.interval_arithmetic import Ball, _next, _out
from .vgg_replay import _center, _tail

log = logging.getLogger(__name__)


def _check(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('dense VGG replay exceeded deadline')


def _diag(p):
    return p.diagonal(dim1=-2, dim2=-1)


def _box_diagonal(r):
    # (sum a_i d_i)^2 <= sum r_i * sum r_i a_i^2 for |d_i| <= r_i.
    return _out(r * r.sum(-1,keepdim=True), r.shape[-1]+2)


def _radius(p):
    diagonal = _diag(p)
    if not bool(((diagonal >= 0.) & (diagonal < 1.e100)).all()):
        raise ArithmeticError('invalid VGG channel envelope')
    return _out(diagonal.sqrt())


def _spatial(p, weight, deadline):
    """Push ellipsoids through a checked 3x3 unit-stride padded convolution."""
    h,w,c,_ = p.shape
    k = weight.shape[0]
    if (weight.shape != (k,c,3,3) or max(c,k)>512 or
            not bool((weight.abs() <= 1024.).all())):
        raise ValueError('unexpected dense VGG weights')
    _radius(p)
    # PSD gives |P_ij| <= max diag(P). Bound each entry's absolute
    # product sum by that quantity times the squared maximum kernel row
    # L1 norm. Two binary64 GEMMs of length <=512, summing nine offsets,
    # scaling and symmetrizing require <1e-12 relative to this magnitude
    # under the standard dot-product model. Allow 1e-11 including the
    # nonnegative bound's own rounding. 1e-240 covers gradual underflow.
    # A symmetric k x k error with entries <= e has spectral norm <= k e.
    peak = _diag(p).amax(-1)
    scale = weight.abs().sum(1).amax(0).square()
    out = p.new_zeros(h,w,k,k)
    mag = p.new_zeros(h,w)
    # Tile rows to avoid an additional full pair of feature matrices.
    step = max(1, (1 << 25)//(w*max(k,c)**2))
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            a = weight[:,:,dy+1,dx+1].contiguous()
            left,right = max(0,-dx),min(w,w-dx)
            if left>=right:
                continue
            for start in range(max(0,-dy), min(h,h-dy), step):
                _check(deadline)
                end = min(start+step,h,h-dy)
                src = p[start+dy:end+dy,left+dx:right+dx]
                out[start:end,left:right].add_((a @ src) @ a.T)
                mag[start:end,left:right].add_(peak[start+dy:end+dy,left+dx:right+dx]
                                                *scale[dy+1,dx+1])
    # For nine arbitrary vectors v_j, (sum v_j)(sum v_j)^T <= 9 sum v_j v_j^T.
    for start in range(0,h,step):
        part = out[start:start+step]
        part.copy_((part+part.transpose(-1,-2))*4.5)
    delta = (mag*(9.e-11*k)+1.e-240).unsqueeze(-1)
    _diag(out).copy_(_next(_diag(out)+delta,1))
    return out


def _combine(p, residual):
    """Enclose the sum with an independent box using weighted Cauchy-Schwarz."""
    diag = _box_diagonal(residual)
    # A diagonal guard covers the rounding of every matrix entry. The
    # positive mixing coefficient affects tightness only.
    alpha = (diag.sum(-1)/_diag(p).sum(-1).clamp_min(1.e-200)).sqrt().clamp(1.e-8,1.e8)
    alpha = torch.exp2(torch.round(torch.log2(alpha)))
    guard = _diag(p).amax(-1)*(1.+alpha)*(p.shape[-1]*1.e-14)+1.e-235
    p.mul_((1.+alpha)[...,None,None])
    extra = _out(diag*(1.+alpha.reciprocal())[...,None]+guard[...,None])
    _diag(p).copy_(_next(_diag(p)+extra,1))
    _radius(p)
    return p


def _activation(center, p, error, pool):
    """Choose a nominal channel or pool winner and enclose every switch."""
    radius = _out(_radius(p)+error)
    if not pool:
        active = center > 0
        p.mul_(active.unsqueeze(-1)).mul_(active.unsqueeze(-2))
        crossing = _next(radius-center.abs(),1).clamp_min(0.)
        extra = torch.where(active,error+crossing,crossing)
        return center.relu(), _combine(p,_out(extra))
    h,w,c = center.shape
    if h%2 or w%2:
        raise ValueError('expected even VGG pooling dimensions')
    cells = torch.stack([center[i::2,j::2] for i in range(2) for j in range(2)])
    best, winner = cells.max(0)
    active = best > 0
    best = best.relu()
    out = p.new_zeros(h//2,w//2,c,c)
    selected = torch.zeros_like(best)
    rounding = torch.zeros_like(best)
    upper = torch.zeros_like(best)
    for m in range(4):
        i,j = divmod(m,2)
        keep = (winner == m) & active
        part = p[i::2,j::2]
        out.add_(part*keep.unsqueeze(-1)*keep.unsqueeze(-2))
        rad = radius[i::2,j::2]
        selected = torch.where(keep,rad,selected)
        rounding = torch.where(keep,error[i::2,j::2],rounding)
        upper = torch.maximum(upper,torch.where(keep,0.,_next(cells[m]+rad,1)))
    # At most one term contributes per entry. Scaling by four is exact.
    # Any loser (including zero) can exceed the chosen affine expression
    # by at most its upper bound minus the latter's lower bound.
    gap = _next(upper-_next(best-selected,-1),1)
    return best, _combine(out.mul_(4.),torch.maximum(rounding,gap))


def _support(p, matrix, deadline):
    """Sum the support sqrt(a P a^T) of each site for every dense row."""
    pieces = []
    h,w,c,_ = p.shape
    for i in range(0,len(matrix),128):
        _check(deadline)
        a = matrix[i:i+128].reshape(-1,c,h*w).permute(2,0,1)
        squared = ((a @ p.reshape(h*w,c,c))*a).sum(-1).hi
        # Zero lies in every channel ellipsoid. A negative upper endpoint
        # would indicate a bad enclosure or a failure of the PSD invariant.
        if not bool(((squared>=0.) & squared.isfinite()).all()):
            raise ArithmeticError('invalid ellipsoid support')
        pieces.append(_out(_out(squared.sqrt()).sum(0),h*w+2))
    return torch.cat(pieces)


@torch.no_grad()
def replay_dense(net, lo, hi, label, rivals, deadline):
    """Return a lower bound for each rival on the original full box."""
    if (lo.dtype != torch.float64 or hi.dtype != torch.float64 or
            len(net.layers) != 16 or any(t.weight.dtype != torch.float64 for t in net.layers)
            or not bool((lo <= hi).all())):
        raise ValueError('expected a checked double VGG model and ordered endpoints')
    box = Ball.endpoints(lo,hi)
    x = box.mid
    p = torch.diag_embed(_box_diagonal(box.rad[0].permute(1,2,0)))
    for index,layer in enumerate(net.layers[:-3]):
        _check(deadline)
        center, error = _center(x,layer)
        p = _spatial(p,layer.weight,deadline)
        out, p = _activation(center[0].permute(1,2,0),p,error[0].permute(1,2,0),layer.pool)
        x = out.permute(2,0,1).unsqueeze(0).contiguous()
        log.info('[vgg-dense] layer=%d max_radius=%.9g',index+1,float(_radius(p).max()))
    _check(deadline)
    features = Ball(x.flatten(),_radius(p).permute(2,0,1).flatten())
    return _tail(features,net.layers[-3:],label,rivals,deadline,
                 input_support=lambda matrix: _support(p,matrix,deadline))
