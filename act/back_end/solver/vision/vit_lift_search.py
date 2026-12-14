"""Numerical parameter proposals for the lifted cut.

The optimizer scores a reduced problem that omits one residual group.
All directions, scales and diagonal weights are replayed independently.
"""
from __future__ import annotations

import time
import torch

from .vit_lift import LiftLayout


def maps(proj):
    patches, size, width = proj.shape

    def embed(x):
        return (proj.transpose(1,2) @ x.reshape(patches,size,-1)).reshape(patches*width,-1)

    def pixels(z):
        return (proj @ z.reshape(patches,width,-1)).reshape(patches*size,-1)

    return embed,pixels


@torch.no_grad()
def iterate(matrix, linear, embed, pixels, steps, initial=None):
    """Find useful unit vectors for the box quadratic relaxation."""
    if steps < 1:
        raise ValueError("lifted box search requires at least one iteration")
    if initial is None:
        seeds = torch.cat((linear[:,None],pixels(matrix[:,:8])),1)
        x = seeds/seeds.norm(dim=1,keepdim=True).clamp_min(1e-18)
    else:
        x = initial
    for _ in range(steps):
        y = pixels(matrix @ embed(x))
        y[:,0] += linear*.5
        diag = y.norm(dim=1).clamp_min(1e-12)
        x = y/diag[:,None]
    return x,diag


@torch.enable_grad()
def optimize(model, fixed, deadline, steps=48, initial=None):
    """Search the parabola widths, Young parameters and ReLU multipliers."""
    embedding = LiftLayout.from_model(model).constant
    t,u = model['states']
    idx, b = model['idx'],model['bidx'].mid
    z = u['z'].mid[idx]
    active = (fixed<0).double()
    z0 = t['z'].mid[t['mixed']]
    take = model['take']
    n = len(take)
    obj = model['obj'].mid[take]
    g = u['gz'].mid[take][:,idx]
    g0 = t['gz'].mid[:embedding,t['mixed']]
    base = model['center'].mid
    qa = model['qa'].mid[:embedding,:embedding]
    qb = model['qb'].mid[take][:,take]
    h = model['h'].mid[:,take][:,:,take].flatten(1)
    embed,pixels = maps(model['proj'].mid)
    x0 = model['x']
    start = embed(x0).flatten()
    if initial is None:
        tau = torch.maximum(z.abs(),u['radius'][idx]*.36).clamp_min(1e-9)
        eta = torch.full_like(z,.22)
        lam = ((-obj[embedding:]).clamp_min(0)/z0.abs().clamp_min(.2)).clamp_min(.018)
        initial = tau,eta,lam
    params = [p.log().requires_grad_(True) for p in initial]
    opt = torch.optim.Adam(params,lr=.1,foreach=False)
    best = -float('inf')
    choice = None
    x = None
    for step in range(steps):
        if time.monotonic() >= deadline:
            break
        tau,eta,lam = [p.exp() for p in params]
        slope = torch.where(fixed<0,.5+.5*z/tau,fixed)
        shift = b*(slope-u['s'][idx])
        linear = obj+g @ shift
        c = base+(b*(tau-z.abs()).square()*active/(4*tau)+shift*z*(1-active)).sum()
        scales = -b*active/(4*tau)
        cost = (qb+(g*(scales*(1+eta))) @ g.T
                +((scales*(1+1./eta)) @ h).reshape(n,n))
        schur = torch.diag(lam)-cost[embedding:,embedding:]
        # A singular proposal cannot establish a leaf. Improve the
        # conditioning before spending time on the large pixel problem.
        _,info = torch.linalg.cholesky_ex(schur.detach())
        if int(info):
            with torch.no_grad():
                params[2].add_(.24)
            continue
        cross = cost[:embedding,embedding:]-g0*(lam*z0.sign())*.5
        intercept = (-linear[embedding:]-lam*z0.abs()).clamp_min(0)[None]*.5
        block = torch.cat((cross,intercept))
        gain = block @ torch.linalg.solve(schur,block.T)
        q = qa+1.12*(cost[:embedding,:embedding]+gain[:embedding,:embedding])
        lin = linear[:embedding]-2*gain[embedding,:embedding]
        l = pixels(lin+2*q @ start).flatten()
        c = c-gain[-1,-1]-lin @ start-start @ q @ start
        refresh = x is None or step%5==0
        x,_ = iterate(q,l,embed,pixels,40 if refresh else 10,None if refresh else x)
        zeta = embed(x)
        value = c-l @ x[:,0]-(zeta*(q @ zeta)).sum()
        if refresh and float(value.detach())>best:
            best = float(value.detach())
            choice = tuple(v.detach() for v in (tau,eta,lam))
        opt.zero_grad(set_to_none=True)
        (-value).backward()
        opt.param_groups[0]['lr'] = .09*(1-step/steps)**.8
        opt.step()
    return choice
