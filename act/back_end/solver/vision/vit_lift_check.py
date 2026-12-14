"""Replay a lifted quadratic margin proof with outward binary64 intervals.

Only numerical proposals (anchors, phase choices, multipliers and bases)
come from the search. The checker constructs the complete signed quadratic
from the affine tape, and certifies all basis changes and eliminations.
"""
from __future__ import annotations

import math
import time
import torch

from .transformer import VIT_GUARD
from . import vit_lift as lift
from .vit_interval import Ball, cat
from .vit_quad_check import _finite
from .vit_lift_search import iterate, maps, optimize


def prepare(model):
    axes = lift.LiftLayout.from_model(model)
    t,u = model['states']
    b = model['b']
    mixed = u['mixed']
    if bool((mixed & (b.lo<0) & (b.hi>=0)).any()):
        raise ArithmeticError("ambiguous output coefficient")
    idx = mixed & (b.hi<0)
    token,channel = idx.nonzero().T
    if not len(token):
        raise ArithmeticError("no negative mixed output coefficient")
    model['idx'] = idx
    model['bidx'] = (b*torch.ones_like(u['s']))[idx]
    d = u['aw'].permute(2,0,1)[channel,:,None,:]
    d = d*torch.eye(axes.attention.tokens,device=d.device,dtype=d.mid.dtype)[token,None,:,None]
    model['directions'] = d
    model['h'] = cat([lift.absolute(u,d[i:i+8]) for i in range(0,len(d),8)])
    model['qa'] = lift.signed(t,axes.attention.split(model['obj'][axes.errors:axes.gates].reshape(
        axes.attention.tokens, axes.attention.width)))
    model['qb'] = lift.signed(u,model['d'])
    rows = torch.arange(len(model['obj']),device=d.device)
    model['take'] = torch.cat((rows[:axes.constant],rows[axes.gates:]))


def _schur(block,schur):
    """Enclose B S^-1 B' by completing the square about a trial solve.

    For S >= delta I, the remainder for any trial Y is at most
    (B-YS)(B-YS)'/delta. The Cholesky factor is only a witness.
    """
    eye = torch.eye(len(schur),device=schur.device,dtype=schur.mid.dtype)
    gap = torch.linalg.eigvalsh(schur.mid.cpu())[0].item()*.5
    if gap<=0:
        raise ArithmeticError("infeasible Schur proposal")
    chol = Ball(torch.linalg.cholesky(schur.mid-gap*eye))
    delta = (Ball(eye.new_full((),gap))-
             (schur-Ball(eye)*gap-chol @ chol.T).abs().sum(-1).hi.max()).lo
    if not bool(delta>0):
        raise ArithmeticError("unverified Schur complement")
    y = Ball(torch.linalg.solve(schur.mid,block.mid.T).T)
    residual = block-y @ schur
    return lift._sym(block @ y.T+y @ residual.T+(residual @ residual.T)/delta)


def _eliminate(model,fixed,params):
    """Eliminate second attention and first ReLU residuals in reverse."""
    axes = lift.LiftLayout.from_model(model)
    t,u = model['states']
    tau,eta,lam = [Ball(_finite(x)) for x in params]
    if not all(bool((v.lo>0).all()) for v in (tau,eta,lam)):
        raise ArithmeticError("nonpositive lifted parameter")
    idx,b = model['idx'],model['bidx']
    z = u['z'][idx]
    free = (fixed<0).double()
    # A negative coefficient times ReLU is a minimum of two affine
    # functions. On free units use ReLU(v) <= (v+tau)^2/(4*tau).
    slope = (.5+z/(2*tau))*free+fixed*(1.-free)
    shift = b*(slope-u['s'][idx])
    g = u['gz'][:,idx]
    obj = model['obj']+g @ shift
    center = model['center']+(b*((z+tau).square()/(4*tau)-z*u['s'][idx])*free
                              +shift*z*(1.-free)).sum()
    direction = model['d']+(model['directions']*shift[:,None,None,None]).sum(0)
    scale = (-b)*free/(tau*4.)
    # (g'xi + d'E)^2 <= (1+eta)(g'xi)^2 + (1+1/eta)(d'E)^2.
    n = len(obj)
    q = (lift.signed(u,direction)+(g*(scale*(1.+eta))) @ g.T
         +((scale*(1.+1./eta)) @ model['h'].flatten(1)).reshape(n,n))

    # z=z0+gz'xi. For an unstable first ReLU, e=ReLU(z)-s*z
    # satisfies e>=0 and e(e+(2s-1)z)=0. Add the latter with
    # multiplier lam. A nonnegative linear coefficient can be dropped.
    mixed = t['mixed']
    sign = 2*t['s'][mixed]-1.
    z0 = t['z'][mixed]*sign
    grad = t['gz'][:axes.gates,mixed]*sign
    b0 = obj[axes.gates:]+lam*z0
    one = torch.zeros_like(obj.mid[:axes.gates])
    one[axes.constant] = 1.
    cross = q[:axes.gates,axes.gates:]-(grad*lam+one[:,None]*b0.clamp_max(0.))*.5
    eye = torch.eye(len(lam),device=q.device,dtype=q.mid.dtype)
    if len(lam):
        gain = _schur(cross, lam*eye-q[axes.gates:,axes.gates:])
        q = q[:axes.gates,:axes.gates]+gain
    # Move the constant-coordinate terms into the objective before
    # applying the spectral majorant to avoid a spurious intercept.
    obj = obj[:axes.gates]-2*q[axes.constant]
    center = center+obj[axes.constant]+q[axes.constant,axes.constant]
    keep = 1.-one
    return center,obj[:axes.constant],obj[axes.errors:axes.gates],q*keep*keep[:,None]


def _major(matrix, axes):
    """Replace coefficient uncertainty by a diagonal quadratic payment."""
    q = lift._sym(matrix)
    weights = torch.ones_like(q.mid[0])
    if len(weights)>axes.errors:
        weights[axes.errors:] = .1
    if len(weights)>axes.constant:
        weights[axes.constant] = 4.
    # 2|x_i x_j| <= x_i² w_j/w_i + x_j² w_i/w_j.
    charge = (Ball(q.rad) @ weights)/weights
    return Ball(q.mid)+torch.diag(charge.hi)


def _factor(matrix,model):
    """Prove matrix <= F F' + a paid entrywise residual."""
    axes = lift.LiftLayout.from_model(model)
    matrix = _major(matrix, axes)
    scale = torch.ones_like(matrix.mid[0])
    scale[axes.errors:] = .2
    s = matrix.mid*scale*scale[:,None]
    vals,basis = torch.linalg.eigh(((s+s.T)*.5).cpu())
    vals,basis = vals.to(s.device),basis.to(s.device)
    basis = basis/scale[:,None]
    pos,neg = vals>1.e-14,vals<0
    plus = Ball(basis[:,pos]*vals[pos].sqrt())
    minus = Ball(basis[:,neg]*(-vals[neg]).sqrt())
    residual = matrix-plus @ plus.T+minus @ minus.T
    # Each patch coordinate varies by at most twice its generator sum.
    # The first attention output is a convex average of values, so
    # |E| <= max |V| + |P*V0| + |L| for L its linear variation.
    t = model['states'][0]
    patch = (model['proj'].abs().sum(1)*2.).flatten()
    extent = cat((patch,Ball(scale.new_ones(1))))
    vlim = (t['v'].abs()+t['vs'].abs()+t['vg'].abs().sum(0)).hi.amax(1,keepdim=True)
    linear = t['p'] @ t['dv']+(t['p']*t['dt']) @ t['v']
    err = ((linear.abs()*extent[:,None,None,None]).sum(0)
           +(t['p'] @ t['v']).abs()+vlim)
    span = cat((extent,axes.attention.join(err).flatten()))
    cost = span @ residual.abs() @ span
    return plus,cost


def _input_cost(proj,q,linear):
    """Upper bound u'P'QP u + linear'u, |u_i|<=1, even for indefinite Q.

    Write D=diag(d)>0. Certify B(P D^-1 P')B' <= beta I and
    Q <= alpha B'B in a numerically chosen basis. Hence P'QP <=
    alpha*beta D. The tangent to the remaining negative quadratic at
    any point gives a box-affine upper bound.
    """
    patches, size, width = proj.shape
    embed,pixels = maps(proj.mid)
    x,d = iterate(q.mid,linear.mid,embed,pixels,100)
    d = Ball(_finite(d))
    if not bool((d.lo>0).all()):
        raise ArithmeticError("invalid box weights")
    gram = proj.transpose(1,2) @ (proj/d.reshape(patches,size,1))
    eye = torch.eye(width,dtype=d.mid.dtype,device=d.device)
    inv = Ball(torch.linalg.solve_triangular(torch.linalg.cholesky(gram.mid),
               eye.expand(patches,-1,-1),upper=False))
    beta = (inv @ gram @ inv.transpose(1,2)).abs().sum(-1).hi.max()
    block = Ball(torch.block_diag(*inv.mid.unbind(0)))
    # T'QT <= alpha (BT)'(BT) via Gershgorin. A norm defect below one
    # certifies that both B and T are invertible.
    r = torch.linalg.inv(block.mid)
    s = r.T @ q.mid @ r
    basis = torch.linalg.eigh(((s+s.T)*.5).cpu())[1].to(s.device)
    change = Ball(r @ basis)
    normalized = block @ change
    eye = torch.eye(len(q),dtype=s.dtype,device=s.device)
    defect = (normalized.T @ normalized-eye).abs().sum(-1).hi.max()
    if not bool(defect<1):
        raise ArithmeticError("singular box basis")
    m = change.T @ q @ change
    diag = Ball(m.mid.diagonal(),m.rad.diagonal())
    maxeig = (diag+(m*(1.-eye)).abs().sum(-1)).hi.max().clamp_min(0)
    safety = Ball(maxeig)/(1.-Ball(defect))*beta
    major = d*Ball(safety.hi)
    y = Ball(x[:,0])
    z = (proj.transpose(1,2) @ y.reshape(patches,size,1)).flatten()
    hy = major*y-(proj @ (q @ z).reshape(patches,width,1)).flatten()
    return major.sum()+(y*hy).sum()+(linear-2*hy).abs().sum()


def checked(model,fixed,params,ratios=(.16,.10,.25)):
    """Check one envelope. For each fixed negative unit the caller
    must take the minimum across *both* choices of its phase.
    """
    if not ratios or any(not math.isfinite(r) or r <= 0 for r in ratios):
        raise ValueError("Young inequality requires positive finite ratios")
    negative = model['bidx'].shape
    if fixed.shape!=negative or not bool(((fixed==-1)|(fixed==0)|(fixed==1)).all()):
        raise ValueError("invalid ReLU alternatives")
    axes = lift.LiftLayout.from_model(model)
    layout = axes.attention
    count = len(model['obj'])-axes.gates
    if (len(params)!=3 or params[0].shape!=negative or params[1].shape!=negative
            or params[2].shape!=(count,)):
        raise ValueError("invalid lifted proposal shape")
    center,linear,d,matrix = _eliminate(model,fixed,params)
    plus,price = _factor(matrix,model)
    t = model['states'][0]
    directions = layout.split(plus[axes.errors:].T.reshape(-1, layout.tokens, layout.width))
    first = lift.signed(t, layout.split(d.reshape(layout.tokens, layout.width)))
    norm = lift.summed(t,directions)
    patch = model['proj']
    patches, size, width = patch.shape
    start = (patch.transpose(1,2) @ model['x'].reshape(patches,size,1)).flatten()
    best = -float('inf')
    for ratio in ratios:
        factor = Ball(linear.mid.new_full((),ratio))
        q = (first+(1.+factor)*(plus[:axes.errors] @ plus[:axes.errors].T)
             +(1.+1./factor)*norm)
        # Coordinates here are [P*(u-x), 1]. Substitution leaves a
        # quadratic on the entire original unit box of pixels.
        q = _major(q, axes)
        z = linear-2*q[:axes.constant,axes.constant]
        q0 = q[:axes.constant,:axes.constant]
        base = center-price-q[axes.constant,axes.constant]-z @ start-start @ q0 @ start
        lin = (patch @ (z+2*q0 @ start).reshape(patches,width,1)).flatten()
        score = _finite((base-_input_cost(patch,q0,lin)).lo)
        best = max(best,float(score))
        if best>VIT_GUARD:
            break
    return best


def _tree(model,fixed,deadline,stats,initial=None):
    """Return a bound only for a complete cover, including on timeout."""
    if time.monotonic()>=deadline:
        return None
    params = optimize(model,fixed,deadline,40 if initial is None else 26,initial)
    if params is None or time.monotonic()>=deadline:
        return None
    score = checked(model,fixed,params,ratios=(.13,.10,.18))
    stats['nodes'] += 1
    if time.monotonic()>=deadline:
        return None
    if score>VIT_GUARD:
        stats['leaves'].append(score)
        return score
    free = fixed<0
    if not bool(free.any()):
        return None
    # Branch on a free upper parabola with a large estimated gap. Since
    # b<0, b*ReLU(z)=min(0,b*z) everywhere. Each child is checked over
    # the whole box. No feasibility assumptions are made about the sign.
    t,idx = model['states'][1],model['idx']
    impact = -model['bidx'].mid*(params[0]-t['z'].mid[idx].abs()).clamp_min(0.)
    j = int(impact.masked_fill(~free,-1.).argmax())
    stats['splits'].append(j)
    values = []
    for phase in (0.,1.):
        child = fixed.clone()
        child[j] = phase
        low = _tree(model,child,deadline,stats,params)
        if low is None:
            return None
        values.append(low)
    return min(values)


@torch.no_grad()
def refine(replay,net,lo,hi,label,rival,tape,deadline):
    """Check the margin over the original box, never a sampled region."""
    stats = dict(nodes=0,leaves=[],splits=[],complete=False)
    point = lift.anchor(net,lo,hi,label,rival,deadline)
    if time.monotonic()>=deadline:
        return None,stats
    model = lift.lift(replay,lo,hi,label,rival,tape,point)
    prepare(model)
    phase = torch.full_like(model['bidx'].mid,-1.)
    low = _tree(model,phase,deadline,stats)
    if low is not None and time.monotonic()<deadline:
        stats.update(complete=True,lower=low)
        return low,stats
    return None,stats
