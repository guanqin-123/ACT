"""Shared phase cover for the six-state piecewise-affine Lyapunov graph.

All certificate computations use outward binary64 Ball arithmetic. Numerical
dual searches choose nonnegative multipliers and tangent points only. The
ellipsoid and every cut are checked again on the original affine maps.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import torch

from act.back_end.interval_arithmetic import Ball, cat


@dataclass(frozen=True)
class Dynamics:
    controller: tuple[torch.Tensor, ...]
    dynamics: tuple[torch.Tensor, ...]
    equilibrium: torch.Tensor
    ceiling: torch.Tensor
    step: torch.Tensor
    factor: torch.Tensor
    ridge: torch.Tensor


@dataclass(frozen=True)
class Property:
    lower: torch.Tensor
    upper: torch.Tensor
    exit_lower: torch.Tensor
    exit_upper: torch.Tensor
    growth: float
    energy_lower: float
    energy_upper: float


def _tensor(a):
    t = torch.as_tensor(a,device='cpu',dtype=torch.float64)
    if not bool(torch.isfinite(t).all()):
        raise ArithmeticError("nonfinite proof parameter")
    return t


def _norm_upper(x):
    return x.square().sum(-1).sqrt().hi


def _dot(x,y):
    return (x*y).sum(-1)


def _deadline(deadline):
    if time.monotonic()>=deadline:
        raise TimeoutError("Lyapunov phase budget")


def _project(constraints, directions, rounds):
    """Coordinate descent proposals for ball supports, including empty cells."""
    m = constraints.mid.numpy()
    a,h = m[:,:,:6],m[:,:,6]
    scale = np.linalg.norm(a,axis=2).clip(1e-14)
    a,h = a/scale[:,:,None],h/scale
    n,k,_ = directions.shape
    x = directions.mid.numpy().copy()
    beta = np.linalg.norm(x,axis=2,keepdims=True).clip(1e-12)
    if not np.any(x):
        # Search a separating hyperplane by projecting the origin.
        beta.fill(1.)
    weights = np.zeros((n,k,h.shape[1]))
    rows,cols = np.arange(n)[:,None],np.arange(k)[None,:]
    for i in range(rounds):
        grad = x @ a.transpose(0,2,1)-beta*h[:,None,:]
        step = np.maximum(grad,-weights)
        j = ((grad-.5*step)*step).argmax(2)
        shift = step[rows,cols,j]
        weights[rows,cols,j] += shift
        x -= a[rows,j]*shift[:,:,None]
        if i%4==3 and k>1:
            beta = np.linalg.norm(x,axis=2,keepdims=True).clip(1e-12)
    return _tensor(weights/scale[:,None,:]).clamp_min(0.)


def _support(constraints, directions, multipliers=None):
    """For Au<=h and ||u||<=1, d'u <= lambda'h + ||d-A'lambda||."""
    if multipliers is None:
        multipliers = _project(constraints,directions,150)
    lm = Ball(_tensor(multipliers).clamp_min(0.))
    price = lm @ constraints
    residual = directions-price[:,:,:6]
    bound = (price[:,:,6]+_norm_upper(residual)).hi
    return _tensor(bound)


def _feasible(constraints):
    zero = Ball(constraints.mid.new_zeros(len(constraints),1,6))
    # A negative upper bound on the zero objective certifies emptiness.
    return _support(constraints,zero,_project(constraints,zero,60))[:,0]>=0


def _chart(p,upper):
    """Prove that the upper Lyapunov sublevel lies in x=R u, ||u||<=1."""
    r = Ball(_tensor(torch.linalg.inv(torch.linalg.cholesky(p.mid).T)
                     *math.sqrt(upper*(1.+1.e-8))))
    gram = r.T @ p @ r
    eye = _tensor(np.eye(6))
    # Strictly positive lower eigenvalue also proves R invertible.
    lower = (_dot(gram,eye)-(gram*(1.-eye)).abs().sum(1)).lo
    if not bool((lower>upper).all()):
        raise ArithmeticError("unverified ellipsoid map")
    return r


def _layer(forms,constraints,deadline):
    """Partition each surviving cell by the signs of the next ReLU layer.

    Forms are [cell,unit,7], representing a'u+b. Each constraint row
    [c,h] means c'u<=h. Both signs at a kink are allowed.
    """
    n,width,_ = forms.shape
    ids = torch.arange(n,device='cpu')
    phase = torch.zeros((n,width),dtype=torch.bool,device='cpu')
    radius = _norm_upper(forms[:,:,:6])
    bias = forms[:,:,6]
    lower = _tensor((bias-radius).lo)
    upper = _tensor((bias+radius).hi)
    possible = torch.stack((lower<=0,upper>=0),dim=2)
    for j in range(width):
        _deadline(deadline)
        rows,active = possible[ids,j].nonzero(as_tuple=True)
        ids,phase = ids[rows],phase[rows]
        phase[:,j] = active.bool()
        sign = (1.-2.*active.double())[:,None]
        condition = forms[ids,j]*sign
        row = cat((condition[:,:6],-condition[:,6:]),1)
        constraints = cat((constraints[rows],row[:,None]),1)
        if not len(ids):
            raise ArithmeticError("empty phase cover")
        if len(ids)>1000 or j==width-1:
            keep = _feasible(constraints)
            ids,phase,constraints = ids[keep],phase[keep],constraints[keep]
            if not len(ids) or len(ids)>8192:
                raise ArithmeticError("unsupported phase count")
    return forms[ids]*phase[:,:,None].double(),constraints


def _aff(weight,x,bias,one):
    return weight @ x+bias[:,None]*one


def _phases(graph,spec,p,deadline):
    r = _chart(p,spec.energy_upper)
    one = _tensor([0.,0.,0.,0.,0.,0.,1.])
    state = cat((r,Ball(one.new_zeros(6,1))),1)
    box = cat((r,-r))
    limits = torch.cat((spec.upper,-spec.lower))
    constraints = cat((box,Ball(limits[:,None])),1)[None]
    c,cb,d = map(Ball,graph.controller)
    a,ab,b,bb,e = map(Ball,graph.dynamics)
    eq,cap = Ball(graph.equilibrium),Ball(graph.ceiling)
    # The two constant paths use identical affine maps. Their final
    # biases cancel before saturation and before the velocity update.
    z,h = _layer(_aff(c,state,cb,one)[None],constraints,deadline)
    z,h = _layer(_aff(d,z,eq[2:]-d @ cb.clamp_min(0.),one),h,deadline)
    limit = cap[:,None]*one
    z,h = _layer(limit-z,h,deadline)
    control = limit-z
    selected = state[[2,5]][None]+control.mid.new_zeros(len(h),1,1)
    z,h = _layer(_aff(a,cat((selected,control),1),ab,one),h,deadline)
    z,h = _layer(_aff(b,z,bb,one),h,deadline)
    rest = (b @ (a @ eq+ab).clamp_min(0.)+bb).clamp_min(0.)
    change = e @ (z-rest[:,None]*one)
    velocity = state[3:]+change
    position = state[:3]+(state[3:]+velocity)*(Ball(graph.step)*.5)
    return state,cat((position,velocity),1),h


def _active_set(constraint,q,c):
    """Polish one dual proposal using a small active set.

    At fixed ball penalty beta, the concave quadratic has Hessian
    2(q-beta I). Eliminating the state leaves a nonnegative least
    squares problem in the face multipliers. Bisection targets a
    stationary point on the unit sphere. Regularization here affects
    search only. Every returned multiplier is replayed on the input.
    """
    norm = np.linalg.norm(constraint[:,:6],axis=1).clip(1e-12)
    g,h = constraint[:,:6]/norm[:,None],constraint[:,6]/norm
    m = len(h)
    best = np.inf
    lo,hi = 0.,max(1.,np.linalg.norm(c)*2)
    output = np.zeros(6),np.zeros(m)
    for _ in range(23):
        beta = (lo+hi)*.5
        inv = .5*np.linalg.inv(beta*np.eye(6)-q)
        gram = g @ inv @ g.T
        bias = h-g @ inv @ c
        gram += np.eye(m)*(np.diag(gram).max()*1e-12)
        weights = np.zeros_like(h)
        active = np.zeros(m,dtype=bool)
        update = True
        for _ in range(48):
            if update:
                grad = bias+gram @ weights
                j = np.where(active,np.inf,grad).argmin()
                if active[j] or grad[j]>=-1e-11:
                    break
                active[j] = True
            trial = np.zeros_like(h)
            trial[active] = np.linalg.solve(gram[np.ix_(active,active)],-bias[active])
            update = (trial[active]>0.).all()
            if update:
                weights = trial
            else:
                bad = active & (trial<=0)
                step = np.min(weights[bad]/np.maximum(weights[bad]-trial[bad],1e-20))
                weights += step*(trial-weights)
                active &= weights>1e-12
                weights[~active] = 0.
        weights = np.maximum(weights,0.)
        point = inv @ (c-g.T @ weights)
        value = weights @ h+np.linalg.norm(c+2*q @ point-g.T @ weights)-point @ q @ point
        if value<best:
            best = value
            output = point,weights/norm
        if np.linalg.norm(point)>1:
            lo = beta
        else:
            hi = beta
    return output


def _stationary(constraints,q,c,b):
    """Propose tangent points and dual multipliers for a concave quadratic."""
    a = constraints.mid.numpy()
    scale = np.linalg.norm(a[:,:,:6],axis=2).clip(1e-14)
    g,h = a[:,:,:6]/scale[:,:,None],a[:,:,6]/scale
    n = len(h)
    rows = np.arange(n)
    weights = np.zeros_like(h)
    beta = np.full((n,1),.0005)
    best = np.full(n,np.inf)
    dual,point = np.zeros_like(weights),np.zeros_like(c)
    for _ in range(7):
        inv = .5*np.linalg.inv(beta[:,:,None]*np.eye(6)-q)
        kg = g @ inv
        norm = (kg*g).sum(2).clip(1e-16)
        x = (inv @ (c-(weights[:,None] @ g)[:,0])[:,:,None])[:,:,0]
        for _ in range(50):
            grad = (g @ x[:,:,None])[:,:,0]-h
            step = np.maximum(grad/norm,-weights)
            j = ((grad-.5*step*norm)*step).argmax(1)
            shift = step[rows,j]
            weights[rows,j] += shift
            x -= kg[rows,j]*shift[:,None]
        value = (b+(weights*h).sum(1)+beta[:,0]
                 +.5*(x*(c-(weights[:,None] @ g)[:,0])).sum(1))
        mask = value<best
        best[mask],dual[mask],point[mask] = value[mask],weights[mask]/scale[mask],x[mask]
        beta = (beta*np.linalg.norm(x,axis=1,keepdims=True).clip(.25,10.)).clip(1e-7,.3)
    return _tensor(point),_tensor(dual).clamp_min(0.)


def _quadratic(forms,constraints,growth,polish,deadline):
    """Upper bound [u;1]' Q [u;1] on each current cell.

    The eigensystem merely proposes directions. Pay for the entire
    reconstruction residual. Use a secant on each positive square and
    a tangent on each negative square, then check the affine support.
    """
    q = forms[:,:6,:6]
    eig,v = torch.linalg.eigh(q.mid)
    v = Ball(_tensor(v.transpose(1,2)))
    pos,neg = Ball(_tensor(eig).clamp_min(0.)),Ball(_tensor(-eig).clamp_min(0.))
    vt = v.transpose(1,2)
    residual = q-vt @ ((pos-neg)[:,:,None]*v)
    # Obtain actual support bounds even for non-unit basis vectors.
    high,low = _support(constraints,v),-_support(constraints,-v)
    # Crossed supports imply an empty domain. Cover it by any interval.
    left,right = Ball(torch.minimum(high,low)),Ball(torch.maximum(high,low))
    c = forms[:,:6,6]+forms[:,6,:6]+(pos[:,:,None]*(left+right)[:,:,None]*v).sum(1)
    b = forms[:,6,6]-(pos*left*right).sum(1)+residual.abs().sum((1,2))
    concave = -(vt @ (neg[:,:,None]*v))
    point,dual = _stationary(constraints,concave.mid.numpy(),c.mid.numpy(),b.mid.numpy())
    def evaluate(x,multipliers):
        anchor = _dot(v,x[:,None])
        linear = c-((2.*neg*anchor)[:,:,None]*v).sum(1)
        constant = b+(neg*anchor.square()).sum(1)
        return _tensor((constant+_support(constraints,linear[:,None],
                                           multipliers[:,None])[:,0]).hi)

    upper = evaluate(point,dual)
    unresolved = (upper>=growth).nonzero().flatten()
    if polish and 0<len(unresolved)<=128:
        for i in unresolved.tolist():
            _deadline(deadline)
            x,lam = _active_set(constraints.mid[i].numpy(),concave.mid[i].numpy(),c.mid[i].numpy())
            point[i],dual[i] = _tensor(x),_tensor(lam)
        upper = torch.minimum(upper,evaluate(point,dual))
    priority = pos.mid*(high-low).square()
    axis = v.mid[torch.arange(len(v),device='cpu'),priority.argmax(1)]
    mid = ((high+low)*.5).gather(1,priority.argmax(1)[:,None])
    return _tensor(upper),_tensor(torch.cat((axis,mid),dim=1))


def _exit_cover(graph: Dynamics, spec: Property, deadline: float):
    """Build a common ellipsoid and affine phase cover for all signed exits."""
    if (not math.isfinite(deadline) or not 0.<spec.energy_lower<=spec.energy_upper
            or not math.isfinite(spec.growth) or not math.isfinite(spec.energy_upper)):
        raise ValueError("invalid Lyapunov certificate inputs")
    _deadline(deadline)
    factor = Ball(graph.factor)
    p = factor.T @ factor+graph.ridge
    state,out,h = _phases(graph,spec,p,deadline)
    _deadline(deadline)
    slopes,offset = out[:,:,:6],out[:,:,6]
    objective = cat((slopes,-slopes),1)
    bounds = cat((offset,-offset),1)+_support(h,objective)
    limits = torch.cat((spec.exit_upper,-spec.exit_lower))
    gap = _tensor((Ball(limits)-bounds).lo)
    return p, state, out, h, objective, limits, gap


def exit_candidates(graph: Dynamics, spec: Property, deadline: float):
    """Map support points of unresolved exits back to the original state.

    The multiplier search can land outside a phase or miss the lower
    energy constraint. Only the original model and formula may accept x.
    """
    _, state, _, h, objective, _, gap = _exit_cover(graph, spec, deadline)
    for flat in gap.flatten().argsort().tolist():
        _deadline(deadline)
        i, j = divmod(flat, gap.shape[1])
        if gap[i, j] > 0:
            break
        point, _ = _active_set(h.mid[i].numpy(), np.zeros((6, 6)), objective.mid[i, j].numpy())
        unit = _tensor(point / max(1., np.linalg.norm(point)))
        x = state.mid[:, :6] @ unit + state.mid[:, 6]
        # Leave a little slack for the upper energy boundary and float32
        # conversion. Also retain the optimizer point for narrow slabs.
        for scale in (1. - 2.**-16, 1.):
            yield (x * scale).clamp(spec.lower, spec.upper).reshape(1, -1).float()


@torch.no_grad()
def certify(graph: Dynamics,spec: Property,deadline: float):
    """Prove all 13 unsafe alternatives infeasible, or return no certificate."""
    p, state, out, h, objective, limits, gap = _exit_cover(graph, spec, deadline)
    offset = out[:,:,6]
    # Revisit only the linear directions that the cheap relaxation
    # could not exclude. One real violation is enough to stop this proof.
    for i,j in (gap<=0.).nonzero().tolist():
        _deadline(deadline)
        _,lam = _active_set(h.mid[i].numpy(),np.zeros((6,6)),objective.mid[i,j].numpy())
        price = _support(h[i:i+1],objective[i:i+1,j:j+1],_tensor(lam)[None,None])[0,0]
        gap[i,j] = _tensor((Ball(limits[j])-price-cat((offset,-offset),1)[i,j]).lo)
        if gap[i,j]<=0.:
            break
    stats = dict(phases=len(h),linear_margins=_tensor(gap.amin(0)).tolist(),levels=[])
    if not bool((gap>0).all()):
        return False,stats
    # For symmetric P the graph's difference-of-products output equals
    # V(x_next)-V(x). Add 2^-10*(V(x)-energy_lower) >= 0 on this slab.
    gain = 2.**-10
    forms = out.transpose(1,2) @ p @ out-(state.T @ p @ state)*(1.-gain)
    one = _tensor([0.,0.,0.,0.,0.,0.,1.])
    forms = forms-Ball(one[:,None]*one)*gain*spec.energy_lower
    for depth in range(14):
        _deadline(deadline)
        upper,split = _quadratic(forms,h,spec.growth,depth>0,deadline)
        keep = upper>=spec.growth
        stats['levels'].append(dict(count=len(h),split=int(keep.sum()),max_upper=float(upper.max())))
        if not bool(keep.any()):
            return time.monotonic()<deadline,stats
        if int(keep.sum())>2048:
            break
        # Complementary cuts of the same binary64 affine function give
        # a complete cover, regardless of the proposed direction.
        decision = split[keep]
        row = Ball(torch.cat((decision,-decision))[:,None])
        h = cat((cat((h[keep],h[keep])),row),1)
        forms = cat((forms[keep],forms[keep]))
    return False,stats
