"""Directional quadratic enclosures about a free anchor for the two-block ViT.

The coordinates are deviations of the four patch embeddings, the first
attention's nonlinear residual, and one scalar per unstable first ReLU.
All operators act on these shared coordinates. The lifted dimension is
independent of the number of image pixels.
"""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from .vit_interval import Ball, cat
from .vit_quad_check import _finite


def anchor(net, lo, hi, label, rival, deadline):
    """Propose a point near the minimizing face. No value is used as evidence."""
    x = torch.zeros_like(lo)
    center, radius = (lo+hi)*.5, (hi-lo)*.5
    with torch.enable_grad():
        for i in range(64):
            if time.monotonic() >= deadline:
                break
            x.requires_grad_(True)
            z = net.forward(center+x*radius)[0]
            grad = torch.autograd.grad(z[label]-z[rival], x)[0]
            x = (x.detach() - (.15*(.95**i))*grad.sign()).clamp(-1, 1)
    return _finite(F.unfold(x, 16, stride=16).transpose(1, 2)[0].flatten())


def _patch_point(x, weight):
    # Pairwise binary64 reduction of 768 products. Eleven additions on a
    # path and one multiply cost < 16 unit roundoffs, including the
    # rounding of the absolute scale. Use a wider factor for underflow.
    terms = x.mid[:,:,None]*weight.mid
    total = terms
    while total.shape[1] > 1:
        if total.shape[1] % 2:
            total = F.pad(total,(0,0,0,1))
        total = total[:,::2]+total[:,1::2]
    radius = (Ball(x.rad) @ weight.abs()+Ball(x.mid.abs()) @ Ball(weight.rad)
              + Ball(terms.abs()).sum(1)*2.**-48 + 1.e-280)
    return Ball(total[:,0],radius.hi)


def _heads(v):
    return v.reshape(*v.shape[:-2], 5, 3, 16).transpose(-3, -2)


def _tokens(v):
    return v.transpose(-3, -2).reshape(*v.shape[:-3], 5, 48)


def _norm(net, x, name):
    w = net.w
    return (x-w[name+'running_mean'])*net._scale(name)+w[name+'bias']


def _zero_mean(x, p):
    return x-(x*p).sum(-1, True)


def _state(tape, q, k, v, p, dq, dk, dv):
    """Enclose score and value variations relative to the new anchor.

    T is the centered linear score deviation, C the centered query/key
    product. All centering uses the *new* probabilities p. The original
    tape still encloses the complete input box.
    """
    def linear(u, v, du, dv):
        return _zero_mean((du @ v.transpose(-1,-2)+u @ dv.transpose(-1,-2))*.25, p)

    q0, k0, v0 = (tape[key] for key in ('q','k','v'))
    qg, kg = tape['qgen'], tape['kgen']
    sq, sk = q-q0, k-k0
    dt = linear(q, k, dq, dk)
    tg, ts = linear(q,k,qg,kg), linear(q,k,sq,sk)
    cross = tape['cross']
    centered = (1.-2.*p)*cross + (p*cross).sum(-1, True)
    cg = (qg @ sk.transpose(-1,-2)+sq @ kg.transpose(-1,-2))*.25
    cs = sq @ sk.transpose(-1,-2)*.25
    er = Ball((_zero_mean(cs,p).abs()+_zero_mean(cg,p).abs().sum(0)+centered).hi)
    raw = Ball((cs.abs()+cg.abs().sum(0)+cross).hi)
    nominal = linear(q0,k0,qg,kg)
    shift = _zero_mean((q0 @ k0.transpose(-1,-2)-q @ k.transpose(-1,-2))*.25,p)
    rt = Ball((nominal.abs().sum(0)+shift.abs()+centered).hi.clamp_min(1e-4))
    # 0 <= exp(u)-1-u <= k*u² on |u|<=rt by monotonicity of its
    # integral remainder coefficient. D is its weighted row sum.
    rem = rt.exp()-1.-rt
    factor = Ball((rem/rt.square()).hi)
    denom = Ball((p*rem).sum(-1,True).hi)
    return dict(p=p, v=v, dq=dq, dk=dk, dv=dv, dt=dt, tg=tg, ts=ts,
                vg=tape['vnoise'].permute(2,0,1,3), vs=v-v0, er=er,
                raw=raw, rt=rt, factor=factor, denom=denom)


def lift(net, lo, hi, label, rival, tape, x):
    """Build a checked affine model in patch and latent coordinates."""
    if net.k != 16 or net.depth != 2:
        raise ValueError("the lifted cut requires the short two-block graph")
    # The residual of the spectral factorization is charged on a box
    # of twice the original patch radii. Verify this precondition even
    # if a caller supplies the search point independently.
    if (not isinstance(x,torch.Tensor) or x.dtype != torch.float64 or x.device != lo.device
            or x.shape != (3072,) or not bool((torch.isfinite(x)&(x.abs()<=1.)).all())):
        raise ValueError("invalid normalized ViT anchor")
    w = net.w
    patch = lambda a: F.unfold(a,16,stride=16).transpose(1,2)[0]
    box = Ball.endpoints(patch(lo),patch(hi))
    weight = w['0.projection.weight'].flatten(1).T
    proj = Ball(box.rad[:,:,None])*weight
    image = Ball(box.mid)+Ball(box.rad)*x.reshape(4,768)
    h = _patch_point(image, weight)+w['0.projection.bias']
    h = cat((w['0.cls_token'].reshape(1,48),h))+w['0.positions'].reshape(5,48)
    mixed = [((t['fc']-t['fr']).lo < 0) & ((t['fc']+t['fr']).hi > 0) for t in tape]
    n = 433+int(mixed[0].sum())
    basis = torch.eye(n, dtype=x.dtype, device=x.device)
    gen = Ball(F.pad(basis[:,:192].reshape(n,4,48),(0,0,1,0)))
    states = []
    for i in (0,1):
        a, b = f'1.{i}.0.fn.', f'1.{i}.1.fn.'
        m = net.mat[6*i:6*i+6]
        norm = _norm(net,h,a+'0.norm.')
        grad = gen*net._scale(a+'0.norm.')
        q,k,v = [_heads(norm @ m[j]+w[a+'1.'+key+'.bias'])
                 for j,key in enumerate(('query','key','value'))]
        dq,dk,dv = [_heads(grad @ mat) for mat in m[:3]]
        # Choose exact binary64 anchors at the second softmax. Keep every
        # local affine discrepancy in coordinate 192, identically one.
        # This avoids repeatedly amplifying an interval center in exp.
        def reset(anchor, deviation):
            point = Ball(anchor.mid)
            return point, deviation + basis[:,192,None,None,None]*(anchor-point)
        if i == 1:
            q,dq = reset(q,dq)
            k,dk = reset(k,dk)
            v,dv = reset(v,dv)
        logits = (q @ k.transpose(-1,-2))*.25
        e = (logits-logits.mid.amax(-1,keepdim=True)).exp()
        p = e/e.sum(-1,True)
        state = _state(tape[i],q,k,v,p,dq,dk,dv)
        dy = _tokens(p @ dv + (p*state['dt']) @ v)
        if i == 0:
            dy = dy+basis[:,193:433].reshape(n,5,48)
        h = h+_tokens(p @ v) @ m[3]+w[a+'1.out.bias']
        gen = gen+dy @ m[3]
        z = _norm(net,h,b+'0.norm.') @ m[4]+w[b+'1.0.bias']
        scale = net._scale(b+'0.norm.')
        gz = (gen*scale) @ m[4]
        aw = (m[3] @ (scale[:,None]*m[4])).reshape(3,16,96)
        # For unstable units, y = s*z + e with s in {0,1}, e >= 0
        # and e*(e+(2*s-1)*z) = 0 exactly. Stable signs come from the
        # original box even when the new center is close to a kink.
        s = torch.where(mixed[i],z.mid>=0,(tape[i]['fc']-tape[i]['fr']).lo>=0).double()
        target = gz*s
        if i == 0:
            residual = x.new_zeros(n,5,96)
            residual[:,mixed[i]] = basis[:,433:]
            target = target+residual
        # Use the same chosen slope in the anchor as in the deviation.
        h = h+(z*s) @ m[5]+w[b+'1.3.bias']
        gen = gen+target @ m[5]
        state.update(z=z, gz=gz, s=s, mixed=mixed[i], aw=aw, radius=tape[i]['fr'].hi)
        if i == 0:
            for key in ('dq','dk','dv','dt'):
                state[key] = state[key][:193]
        states.append(state)
    weights = w['2.2.weight'][label]-w['2.2.weight'][rival]
    coeff = (weights*net._scale('2.1.'))/5.
    center = (_norm(net,h.sum(0)/5.,'2.1.')*weights).sum()+w['2.2.bias'][label]-w['2.2.bias'][rival]
    obj = (gen*coeff).sum((1,2))
    b = coeff @ m[5].T
    d = _heads((coeff+((b*s) @ m[4].T)*scale) @ m[3].T)
    return dict(states=states, proj=proj, center=center, obj=obj, b=b, d=d, x=x)


def _project(d,v,p):
    """For a batch of directions, project and center the value generators."""
    u = d @ v.transpose(-1,-2)
    return _zero_mean(u,p)


def _supports(t,d):
    """Cache per-patch Cauchy bounds for many first-layer projections."""
    if 'metrics' not in t:
        p = t['p']
        v = t['vg']
        uc = v[:,:,None]-(p @ v)[:,:,:,None,:]
        val = t['v'][:,None]-(p @ t['v'])[:,:,None,:]
        gap = uc-((t['tg']*p)[...,None]*val).sum(-2,True)
        def gram(z):
            # Each group encloses 768 symbols. The two-norm estimate is
            # made per patch to preserve the disjoint token supports.
            a = z.reshape(4,768,3,5,5,16).permute(0,2,3,4,1,5)
            return (a.transpose(-1,-2) @ a)*768.
        t['metrics'] = gram(uc),gram(gap)
    def project(metric):
        a = d.permute(1,2,3,0)[:,:,None]
        squared = (a*(metric @ a)).sum(-2)
        return squared.sqrt().sum(0).permute(3,0,1,2)
    return tuple(project(m) for m in t['metrics'])


def _coefficients(t,d):
    p = t['p']
    g = _project(d,t['v'],p)
    us = _project(d,t['vs'],p)
    gap = us-(p*t['ts']*g).sum(-1,True)
    cen, mass = us.abs(), gap.abs()
    if len(d)>64 and len(t['vg'])==3072:
        rc,rm = _supports(t,d)
        return g,Ball((cen+rc).hi),Ball((mass+rm).hi)
    # Exact directional support, with a bounded intermediate footprint.
    chunk = max(32,2**21//max(1,d.mid.numel()//16*5))
    for j in range(0,len(t['vg']),chunk):
        sl = slice(j,j+chunk)
        uv = _project(d[:,None],t['vg'][sl],p)
        cen = cen+uv.abs().sum(1)
        mass = mass+(uv-(p*t['tg'][sl]*g[:,None]).sum(-1,True)).abs().sum(1)
    return g,Ball(cen.hi),Ball(mass.hi)


def _gram(x,w):
    v = x.flatten(1)
    return (v*w.flatten()) @ v.T


def _quadratic(t,d,absolute):
    """Enclose signed or absolute projected attention remainder by a form.

    For one head/query, write Vbar=V-E_p V and L=E_p[dV+T*Vbar].
    With c=dQ dK'/4, C=c-E_p c, u=T+C, R=exp(u)-1-u and D=E_p R,
    the exact residual after subtracting L is

      E_p[T*dVbar + c*(Vbar+dVbar) + R*(Vbar+dV-L)] / (1+D).

    Signed terms retain their bilinear parts. Absolute bounds additionally
    use |e|² <= sup|e| |e| for a projected scalar residual e.
    """
    p,dt = t['p'],t['dt']
    g,cen,mass = _coefficients(t,d)
    if absolute:
        # One row of d per scalar query combination, returned separately.
        raw = t['raw']*(g.abs()+cen)
        linear = t['tg'].abs().sum(0)+t['ts'].abs()
        rem = t['factor']*t['rt'].square()*(mass+g.abs())
        radius = Ball((p*(linear*cen+raw+rem)).sum((1,2,3)).hi)
        rem_mass = mass+g.abs()
        spread = Ball(torch.ones_like(p.mid))
    else:
        radius = None
        rem_mass = (mass-g).clamp_min(0.)
        spread = Ball((t['denom']/(1.+t['denom'])*.5).hi)

    # Substitute (T+C)^2 <= (1+a)T² + (1+1/a) sup|C| |C|.
    ratio = Ball((2*t['er'].mid/t['rt'].mid).clamp(.03,3.))
    coeff = p*t['factor']*rem_mass
    penalty = coeff*(1.+1./ratio)*t['er']
    cross = (spread*g.abs()+cen)*p + penalty*(1.-2.*p)+p*penalty.sum(-1,True)
    square = coeff*(1.+ratio)
    return g,spread,cross,square,radius


def _dot_cost(t,cross,square):
    x,y = t['dq'],t['dk']
    xn = x.mid.square().sum((0,3)).sqrt()
    yn = y.mid.square().sum((0,3)).sqrt()
    balance = Ball((yn[:,None,:]/xn[:,:,None].clamp_min(1e-12)).clamp(1e-4,1e4))
    aq = (cross*balance).sum(-1)*.125
    ak = (cross/balance).sum(-2)*.125
    return (_gram(t['dt'],square)
            +(x*aq[...,None]).flatten(1) @ x.flatten(1).T
            +(y*ak[...,None]).flatten(1) @ y.flatten(1).T)


def _sym(x):
    return (x+x.T)*.5


def _balance(t,u):
    denom = t['dt'].mid.square().sum(0).clamp_min(1e-20)
    return Ball((u.mid.square().sum(1)/denom).sqrt().clamp(1e-4,1e4))


def signed(t,d):
    """Return a matrix Q such that d·E >= -z'Qz."""
    g,spread,cross,square,_ = _quadratic(t,d[None],False)
    p,dt = t['p'],t['dt']
    u = _project(d,t['dv'],p)
    balance = _balance(t,u[None])[0]
    q = _dot_cost(t,cross[0],square[0]+p*spread*balance*.5)
    q = q+_gram(u,p*spread/balance*.5)
    # 1/(1+D) = 1-spread +/- spread. Charge the symmetric errors
    # before collecting the signed terms, since D depends on the query.
    row = p*(1.-spread)
    product = (dt*row).flatten(1) @ u.flatten(1).T
    dot = t['dq'].flatten(1) @ (((row*g[0]) @ t['dk']).flatten(1)).T
    return _sym(q-product-dot*.25)


def absolute(t,d):
    """Return one PSD upper bound for each (d_j·E)^2."""
    _,_,cross,square,radius = _quadratic(t,d,True)
    p,dt = t['p'],t['dt']
    u = _project(d[:,None],t['dv'],p)
    balance = _balance(t,u)
    results = []
    for j in range(len(d)):
        q = _dot_cost(t,cross[j],square[j]+p*balance[j]*.5)
        results.append((_sym(q+_gram(u[j],p/balance[j]*.5))*radius[j])[None])
    return cat(results)


def summed(t,d):
    """Return one PSD upper bound for the sum of (d_j·E)^2."""
    _,_,cross,square,radius = _quadratic(t,d,True)
    p = t['p']
    w = radius[:,None,None,None]
    cross = (cross*w).sum(0)
    square = (square*w).sum(0)
    # Collect the projected 16x16 value forms before applying the
    # generators. This keeps the temporary independent of the rank.
    uc = t['dv'][:,:,None]-(p @ t['dv'])[:,:,:,None,:]
    dv = uc.permute(1,2,3,4,0)
    proj = d.permute(1,2,3,0)[:,:,None]
    gram = dv.mid @ dv.mid.transpose(-1,-2)
    norms = (proj.mid*(gram @ proj.mid)).sum(-2).clamp_min(0.)
    den = t['dt'].mid.square().sum(0).clamp_min(1.e-20)
    balance = Ball((norms.permute(3,0,1,2)/den).sqrt().clamp(1e-4,1e4))
    square = square+(w*p*balance*.5).sum(0)
    coef = (w*p/balance*.5).permute(1,2,3,0)
    metric = (proj*coef[...,None,:]) @ proj.transpose(-1,-2)
    uv = uc.flatten(1) @ (metric @ dv).reshape(-1,len(uc))
    return _sym(_dot_cost(t,cross,square)+uv)
