"""Interval zonotope operators shared by the ViT root and affine extensions."""
import math
import torch

from act.back_end.interval_arithmetic import Ball, cat, fresh, where
from .transformer import DEFAULT_SCORE_SCALE


def half_scale(scale, like):
    """Multiplier for the two Young terms bounding scale times a dot product."""
    half = scale * .5
    if 2 * half == scale:
        return half
    return Ball(like.mid.new_full((), scale)) * .5


def _rad(x):
    return x[1:].abs().sum(0)


def _aff(x,w,b):
    z = x @ w
    return cat((z[:1]+b,z[1:]))


def _add(x,y):
    return cat((x+y[:len(x)],y[len(x):]))


def _ellipsoid(x):
    g = x[1:].permute(1,2,0,3)
    w = Ball(g.mid.norm(dim=-1,keepdim=True).clamp_min(1e-12))
    return ((g.transpose(-1,-2) @ (g/w)) * w.sum(-2,True)).flatten(2)


def _attention(q, k, v, short, *, scale=DEFAULT_SCORE_SCALE):
    """Independent enclosure of softmax(scale Q Kᵀ) V with shared symbols."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("expected a finite positive score multiplier")
    if (any(len(x.shape) != 4 or min(x.shape) < 1 or x.device != q.device for x in (q,k,v))
            or q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3]
            or q.shape[-1] != k.shape[-1]):
        raise ValueError("incompatible interval attention axes")
    qc,kc,vc = q[0],k[0],v[0]
    rq,rk,rv = [Ball(_rad(x).hi) for x in (q,k,v)]
    kt = kc.transpose(-1,-2)
    logits = (qc @ kt)*scale
    scores = (logits - logits.mid.amax(-1,keepdim=True)).exp()
    p = scores/scores.sum(-1,True)
    ds = (q[1:] @ kt + qc @ k[1:].transpose(-1,-2))*scale
    dt = ds - (ds*p).sum(-1,True)
    cross = (rq @ rk.transpose(-1,-2))*scale
    if short:
        s = _ellipsoid(q) @ _ellipsoid(k).transpose(-1,-2)
        cross = Ball(torch.minimum(cross.hi,(s.sqrt()*scale).hi))
    er = Ball(((1-2*p)*cross + (p*cross).sum(-1,True)).hi.clamp_min(0))
    a = Ball(dt.abs().sum(0).hi)
    rt = Ball((a+er).hi)
    rem = Ball((rt.exp()-1-rt).hi.clamp_min(0))
    d = Ball((p*rem).sum(-1,True).hi)
    e1 = p*(er + torch.maximum((rem+(rt-1).clamp_min(0)*d).hi,((1+rt)*d).hi))
    dp = p*dt
    rp = Ball(torch.minimum((dp.abs().sum(0)+e1).hi,
                torch.maximum((p-p*(-rt).exp()/(1+d)).hi,(p*rt.exp()-p).hi)))
    e = Ball(e1.hi)
    bias = Ball(torch.zeros_like(p.mid))
    if short:
        hi = cross+rem
        up = Ball(torch.maximum(hi.hi,((hi+a*d)/(1+d)).hi))
        dn = Ball(torch.maximum(cross.hi,((cross+a*d)/(1+d)).hi))
        e2 = p*(up+dn)*.5
        use2 = (e2.hi < e.hi).all(-1,keepdim=True)
        bias = where(use2,p*(up-dn)*.5,0.)
        e = where(use2,Ball(e2.hi),e)
    base = p @ vc
    off = bias@vc-bias.sum(-1,True)*base
    z = cat(((base+off)[None],p @ v[1:] + dp@vc))
    h,t,f = base.shape
    eye = torch.eye(h*t,dtype=q.mid.dtype,device=q.device).reshape(h,t,1,h,t,1)
    prob = ((e[...,None]*(vc[:,None]-base[:,:,None]))[:,:,:,None,None,:]*eye).reshape(-1,h,t,f)
    err = Ball((rp@rv).hi)
    yr = Ball((_rad(z)+prob.abs().sum(0)+err+off.abs()).hi)
    tape = dict(q=qc,k=kc,v=vc,p=p,e=e,bias=bias,rp=rp,err=err,rq=rq,rk=rk,rv=rv,yr=yr)
    if short:
        tape.update(vnoise=v[1:].permute(1,2,0,3),qgen=q[1:],kgen=k[1:],dt=dt,
                    er=er,cross=cross,rt=rt)
    return cat((z,prob,fresh(err.mid))),tape


def _relu(z):
    box = Ball(z.mid[0], (Ball(_rad(z).hi)+z.rad[0]).hi)
    l,u = box.lo,box.hi
    mixed = (l<0)&(u>0)
    slope = torch.where(mixed,u/torch.where(mixed,u-l,1.),(l>=0).double()).clamp(0,1)
    # For any chosen slope in [0,1], enclose ReLU(x) - slope*x
    # by its extremal endpoint gaps and zero.
    gap = torch.where(mixed,torch.maximum((Ball(slope)*(-l)*.5).hi,
                                          ((1-Ball(slope))*u*.5).hi),0.)
    y = z*slope
    return cat((y[:1]+gap,y[1:],fresh(gap)))
