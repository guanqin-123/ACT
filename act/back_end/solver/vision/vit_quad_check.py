"""Enclose the correlated quadratic cut for short sequences.

Numerical optimizers select free positive parameters and coordinate systems.
Ball arithmetic then checks their effect, including nonorthogonality of the
spectral basis and the residual of each low-rank product.
"""
import torch

from .transformer import DEFAULT_SCORE_SCALE, VIT_GUARD
from .vit_interval import Ball, cat, half_scale


def _b(x):
    return x if isinstance(x, Ball) else Ball(x)


def _finite(tensor):
    if not bool(torch.isfinite(tensor).all()):
        raise ArithmeticError("nonfinite quadratic enclosure")
    return tensor


def _choose_d(g, rounds):
    """Heuristic only. Any strictly positive diagonal gives a valid bound."""
    h = g
    for i in range(max(1, rounds)):
        d = h.norm(dim=0).clamp_min(1e-20)
        d = (d / d.sum()).clamp_min(1e-11)
        if i+1 < rounds:
            h = ((g / d) @ g.T) @ h
            h = h / h.norm().clamp_min(1e-20)
    return _finite(d)


def _spectral(s, basis):
    """Bound the Rayleigh quotient of a symmetric matrix in a trial basis.

    Write x=Qy. The absolute row sums of Q' S Q bound the numerator per
    ||y||². If ||Q' Q - I||_inf < 1, Q is invertible and the denominator
    per ||y||² is at least 1-||Q' Q - I||_inf.
    """
    q = Ball(basis)
    eye = torch.eye(len(basis), dtype=basis.dtype, device=basis.device)
    defect = (q.T @ q - eye).abs().sum(-1).hi.max()
    if not bool(defect < 1.):
        raise ArithmeticError("uncertified spectral basis")
    numerator = (q.T @ s @ q).abs().sum(-1).hi.max()
    return _finite((Ball(numerator) / (Ball(defect) * -1. + 1.)).hi)


def _energy(g, rounds=6):
    """For |x_i|<=1, ||Gx||² <= sum(d) lambda_max(G diag(1/d) G')."""
    # Separate coefficient uncertainty before changing basis. Dense basis
    # changes can otherwise amplify the same interval error many times.
    perturb = Ball(g.rad).sum(-1).square().sum().sqrt()
    d = Ball(_choose_d(g.mid, rounds))
    if not bool((d.lo > 0).all()):
        raise ArithmeticError("invalid spectral weights")
    mid = Ball(g.mid)
    s = (mid / d) @ mid.T
    seed = _finite(s.mid)
    basis = torch.linalg.eigh(((seed + seed.T) * .5).cpu())[1].to(seed.device)
    spectral = ((d.sum() * _spectral(s, basis)).sqrt() + perturb).square().hi
    by_row = g.abs().sum(-1).square().sum().hi
    return _finite(torch.minimum(spectral, by_row))


def _joint_energy(g, linear, proposal=None):
    """Certify an upper bound on ||Gx||² + c'x over a shared unit box.

    For positive D with H=D-G'G positive semidefinite and any y,
    x'G'Gx + c'x <= trace(D) + y'Hy + ||c-2Hy||_1.
    Candidate y and D never enter the proof without a spectral check.
    """
    mat = g.mid
    lin = linear.mid
    # Projected iterations choose a diagonal. They operate in the dual
    # relaxation only, without evaluating any network inputs.
    seeds = torch.cat((lin[:,None]*.05,mat[:8].T),1)
    x = seeds/seeds.norm(dim=1,keepdim=True).clamp_min(1e-18)
    for _ in range(40):
        y = mat.T @ (mat@x)
        y[:,0] += lin*.5
        d = y.norm(dim=1).clamp_min(1e-12)
        x = y/d[:,None]
    if proposal is not None:
        proposal['x'] = x.detach()
    y = Ball(_finite(x[:,0]))
    d = Ball(_finite(d))
    exact = Ball(mat)
    s = (exact/d) @ exact.T
    basis = torch.linalg.eigh(((s.mid+s.mid.T)*.5).cpu())[1].to(mat.device)
    diag = d*_spectral(s,basis)
    hy = diag*y-exact.T@(exact@y)
    upper = diag.sum()+(y*hy).sum()+(linear-2*hy).abs().sum()
    error = Ball(g.rad).sum(-1)
    payment = (error*(2*exact.abs().sum(-1)+error)).sum()
    return _finite((upper+payment).hi)


def _balance(x, y):
    """Choose the scale of xy >= -(a*x-y/a)²/4."""
    return (y.mid.norm(dim=0) / x.mid.norm(dim=0).clamp_min(1e-18)).clamp(.001, 1000.).sqrt()


def _attention(t, direction, aggregate=False, recenter=True, *, score_scale=DEFAULT_SCORE_SCALE):
    """Enclose a scalar attention residual as -offset minus squared forms."""
    p, v = _b(t["p"]), _b(t["v"])
    dt, er, cross = (_b(t[name]) for name in ("dt", "er", "cross"))
    g = direction @ v.transpose(-1, -2)
    g = g - (g*p).sum(-1, keepdim=True)
    # V generators are stored as [head, key, symbol, feature].
    vgen = _b(t["vnoise"]).transpose(1, 2).transpose(0, 1)
    dv = direction @ vgen.transpose(-1, -2)
    linear = (p * (dv + dt*g)).sum(-1, keepdim=True)
    # The anchor shift is outside the softmax denominator.
    offset = (_b(t["bias"])*g).sum()
    centered = dv - (p * dv).sum(-1, keepdim=True)
    cubic = p*centered.abs().sum(0)
    if not aggregate:
        offset = offset + (cross*cubic).sum()

    # R(t)=exp(t)-1-t is nonnegative. The coefficient R(t)/t² increases
    # with t by its integral representation. Evaluate at a positive upper
    # bound to avoid division by a tiny number or cancellation near zero.
    rt = Ball(_b(t["rt"]).hi.clamp_min(1e-3))
    rem = (rt.exp() - 1. - rt).clamp_min(0.)
    k = Ball((rem / rt.square()).hi)
    mass = p * k * ((dv - linear).abs().sum(0) - g).clamp_min(0.)
    ratio = (er.mid / (dt.mid.abs().sum(0)*.3).clamp_min(1e-18)).clamp(.01, 100.)
    # (dt + centered cross)² <= (1+a)dt² + (1+1/a)er².
    penalty = mass * (Ball(torch.ones_like(ratio))/ratio + 1.) * er
    if not aggregate:
        offset = offset + (penalty * er).sum()
    rem_factor = dt * Ball((mass * (Ball(ratio) + 1.)).hi.clamp_min(0.)).sqrt()
    # E_p dt = 0, so subtracting the weighted mean from the value
    # deviation leaves the exact bilinear form unchanged.
    factor = centered if recenter else dv
    scale = _balance(dt, factor)
    product = (dt * scale - factor / scale) * p.sqrt() * .5

    # Denominators differ by query. For each row, 1/(1+D) is enclosed by
    # [1-2*delta, 1]. Correct the centered coefficient before combining
    # rows. All other penalties above are nonpositive in each query.
    d = (p * rem).sum(-1, keepdim=True)
    delta = Ball((d / (d + 1.) * .5).hi.clamp(0., .5))
    coeff = p * g
    pair_weight = delta * coeff.abs()
    if not aggregate:
        offset = offset + (pair_weight * cross).sum()
    target = coeff * (delta * -1. + 1.)
    # Any floating-point factors are admissible once the residual of the
    # represented product is paid for. No orthogonality assumption is used.
    u, sigma, vh = torch.linalg.svd(_finite(target.mid), full_matrices=False)
    u, sigma, vh = Ball(u), Ball(sigma.clamp_min(0.)), Ball(vh)
    residual = target - (u * sigma[:, None, :]) @ vh
    offset = offset + (residual.abs() * cross).sum()
    q = u.transpose(-1, -2) @ _b(t["qgen"])
    key = vh @ _b(t["kgen"])
    a = _balance(q, key)
    # Each squared factor carries scale/4, so its multiplier must
    # enclose sqrt(scale)/2. The quarter-scale case is exactly binary.
    multiplier = (.25 if score_scale == .25
                  else Ball(p.mid.new_full((), score_scale)).sqrt() * .5)
    dot = (q * a - key / a) * sigma.sqrt()[..., None] * multiplier
    mats = [rem_factor.flatten(1),product.flatten(1),dot.flatten(1)]
    if aggregate:
        # Centered cross is c_j - E_p c. The nonnegative coefficient
        # penalty_j |c_j - E_p c| is bounded after collecting like terms.
        # For each scale * |Q_i K_j|, distribute the payment between the two
        # vector squares. All queries and projected terms share their basis.
        mass_c = (pair_weight + cubic + penalty*(1-2*p) + p*penalty.sum(-1,True))
        major = Ball(mass_c.hi.clamp_min(0.))
        q0,k0 = t['qgen'],t['kgen']
        qn = q0.mid.square().sum((0,3)).sqrt()
        kn = k0.mid.square().sum((0,3)).sqrt()
        balance = (kn[:,None,:]/qn[:,:,None].clamp_min(1e-12)).clamp(1.e-4,1.e4)
        half = half_scale(score_scale, p)
        aq = (major*balance).sum(-1)*half
        ak = (major/balance).sum(-2)*half
        mats += [(q0*aq.sqrt()[...,None]).flatten(1),(k0*ak.sqrt()[...,None]).flatten(1)]
    return offset,mats


def _pad(x, n):
    if n < len(x):
        raise ValueError("generator basis is too small")
    if n == len(x):
        return x
    return cat((x, Ball(x.mid.new_zeros(n-len(x), x.mid.shape[1]))), 0)


@torch.no_grad()
def quadratic(net, tape, weights, center, radius, width=.45, rounds=6, joint=False,
              aggregate=False, positive=.45, proposal=None):
    """Return one scalar certified lower enclosure, with radius in patch order."""
    weights, center, radius = map(_b, (weights, center, radius))
    shape = net.params.patch_shape
    if radius.shape == (1, *shape):
        radius = radius[0]
    if (not net.params.tight or len(tape) != net.depth
            or weights.shape != (net.layout.width,) or radius.shape != shape
            or center.mid.ndim != 0 or center.mid.dtype != torch.float64):
        raise ValueError("expected one margin with a complete tight attention tape")
    val = center
    ones = Ball(weights.mid.new_ones(net.layout.tokens, 1))
    a = (weights * net._scale(net.params.final_norm)) * ones / net.layout.tokens
    factors = []
    pending = []
    recenter = proposal is not None and 'shifts' in proposal
    if recenter and not joint:
        raise ValueError('affine corrections require the joint objective')
    for i in reversed(range(net.depth)):
        state = tape[i]
        block = net.params.blocks[i]
        b = a @ block.reduce.weight.T
        c, r = _b(state["fc"]), _b(state["fr"])
        active = (c - r).lo >= 0
        mixed = ~(active | ((c+r).hi <= 0))
        upper = mixed & (b.lo < 0.)
        # Take a fixed slope s around the uncertain center c. The upper
        # parabola (x+tau)^2/(4*tau) equals s*x + tau*s*(1-s) +
        # (x-tau*(2*s-1))²/(4*tau). For mixed negative coefficients
        # bound the off-center terms by their scalar support at radius r.
        tau = Ball(torch.maximum(c.abs().hi, r.hi * width).clamp_min(1e-12))
        chosen = (.5 + .5 * c.mid / tau.mid).clamp(0., 1.)
        if positive != width:
            ps = (.5+.5*c.mid/(positive*r.hi).clamp_min(1e-18)).clamp(0.,1.)
            chosen = torch.where(upper,chosen,ps)
        if proposal is not None:
            if i in proposal:
                # Proposed positive slopes and quadratic scales are free
                # parameters. Recheck the entire cut for the chosen values.
                scale,lower = proposal[i]
                tau = Ball(scale.clamp_min(1.e-8))
                upper_choice = .5 + .5*c.mid/tau.mid
                # A slope outside [0,1] is legal only for a known negative
                # coefficient with a quadratic upper bound.
                upper_choice = torch.where(b.hi<0.,upper_choice,upper_choice.clamp(0.,1.))
                chosen = torch.where(upper,upper_choice,lower.clamp(0.,1.))
            proposal[i] = (tau.mid,chosen)
        slope = Ball(torch.where(mixed, chosen, active.double()))
        gap = (c - tau * (slope*2. - 1.)).abs()
        shift = tau * slope * (1.-slope) + gap * (r*2. + gap) / (tau*4.)
        val = val + (b * (slope*c - _b(state["zc"])) +
                     b.clamp_max(0.) * mixed.double() * shift).sum()
        if bool(upper.any()):
            scale = ((b[upper] * -1.).clamp_min(0.) / (tau[upper] * 4.)).hi
            factors.append(_b(state["fg"])[:, upper] * Ball(scale.clamp_min(0.)).sqrt())
        if recenter and i in proposal['shifts']:
            # Preactivation deviation is exactly fg.T @ xi for some shared
            # noise xi. Add the same linear term on the backward path and
            # subtract its generator coefficients in the joint objective.
            delta = Ball(proposal['shifts'][i]*upper.double())*b
            fg = state['fg']
            pending.append((fg*delta).sum((1,2)))
            adj = b*slope+delta
        else:
            adj = b*slope
        a = a + ((adj) @ block.expand.weight.T) * net._scale(block.mlp_norm)
        d = net.layout.split(a @ block.output.weight.T)
        val = val - (Ball(d.rad) * _b(state["yr"])).sum()
        d = Ball(d.mid)
        offset, mats = _attention(state, d, aggregate=aggregate and i == net.depth-1,
                                  recenter=recenter, score_scale=net.params.score_scale)
        val = val - offset
        factors.extend(mats)
        q, k, v, p = (_b(state[name]) for name in ("q", "k", "v", "p"))
        dv = d @ v.transpose(-1, -2)
        ds = p * (dv - (dv*p).sum(-1, keepdim=True)) * net.params.score_scale
        routes = (ds @ k, ds.transpose(-1, -2) @ q, p.transpose(-1, -2) @ d)
        h = []
        for z, projection, name in zip(routes, block.qkv, ("rq", "rk", "rv")):
            # The route multiplies a centered deviation, bounded by the
            # corresponding forward radius. Pay for the interval remainder
            # exactly once before backpropagating the nominal coefficient.
            val = val - (Ball(z.rad) * _b(state[name])).sum()
            h.append(net.layout.join(Ball(z.mid)) @ projection.weight.T)
        a = a + (h[0]+h[1]+h[2]) * net._scale(block.attention_norm)

    dx = (a[1:] @ net.params.patch_weight.flatten(1)) * radius
    n = max(len(x) for x in factors)
    if joint:
        g = cat([_pad(x,n).T for x in factors],0)
        lin = _pad(dx.reshape(-1,1),n).flatten()
        for amount in pending:
            lin = lin - _pad(amount.reshape(-1,1),n).flatten()
        return _finite((val-_joint_energy(g,lin,proposal)).lo)
    beta = Ball(dx.mid.abs().sum().clamp_min(1e-12))
    factors.append(dx.reshape(-1, 1) / (beta * 2.).sqrt())
    g = cat([_pad(x, n).T for x in factors], 0)
    energy = _energy(g, rounds)
    return _finite((val - energy - beta * .5).lo)


@torch.no_grad()
def tighten_last(net,tape,weights,deadline):
    """Bound each influential last FF preactivation's attention remainder.

    For a single query and output direction the nonlinear error is bounded
    on both sides. Replacing a scalar residual by an independent symbol is
    an outer approximation, including when several directions are refined.
    """
    import time
    t = dict(tape[-1])
    block = net.params.blocks[-1]
    scale = net._scale(block.mlp_norm)
    aw = (block.output.weight @ (scale[:,None]*block.expand.weight)).reshape(net.layout.heads, net.layout.head_dim, -1)
    b = ((weights*net._scale(net.params.final_norm))/net.layout.tokens) @ block.reduce.weight.T
    mixed = ((t['fc']-t['fr']).lo<0)&((t['fc']+t['fr']).hi>0)
    n = len(t['qgen'])
    linear = t['fg'][:n]
    eps = t['fg'][n:].abs().sum(0).hi
    priority = (-b.lo).clamp_min(0)*eps*mixed
    count = 0
    for idx in priority.flatten().argsort(descending=True)[:int((priority>0).sum())].tolist():
        if time.monotonic()+2.>=deadline:
            break
        token,channel = divmod(idx, net.params.gate_shape[-1])
        sel = slice(token,token+1)
        part = {k:t[k][:,sel] for k in ('p','bias','cross','rt','er')}
        part.update(qgen=t['qgen'][:,:,sel], dt=t['dt'][:,:,sel],
                    kgen=t['kgen'],v=t['v'],vnoise=t['vnoise'])
        direction = aw[:,None,:,channel]
        highs = []
        for d in (direction,-direction):
            offset,factors = _attention(part, d, recenter=False, score_scale=net.params.score_scale)
            highs.append((offset+_energy(cat([x.T for x in factors]),5)).hi)
        new = torch.maximum(*highs)
        if bool(torch.isfinite(new)&(new>=0)&(new<eps[token,channel])):
            eps[token,channel] = new
            count += 1
    from .vit_interval import fresh
    t['fg'] = cat((linear,fresh(eps)))
    t['fr'] = Ball((linear.abs().sum(0)+eps).hi)
    return [*tape[:-1], t], count


@torch.no_grad()
def optimize_cut(net,tape,weights,center,radius,deadline,steps=8,*,recenter=False):
    """Update quadratic scales using moments of the lifted dual relaxation."""
    import time
    proposal = {'shifts':{}} if recenter else {}
    verified = []
    for j in range(steps):
        if time.monotonic()+2. >= deadline:
            break
        v = quadratic(net,tape,weights,center,radius,width=.38,joint=True,
                      aggregate=True,positive=.06,proposal=proposal)
        verified.append(float(v))
        if float(v)>VIT_GUARD:
            break
        x = proposal['x']
        rate = min(.6,2./(j+2))
        for i,t in enumerate(tape):
            old, prev = proposal[i]
            g = t['fg'].mid
            moments = g.flatten(1).T @ x[:len(g)]
            mu = t['fc'].mid - moments[:,0].reshape_as(old)
            tau = (mu.square()+moments[:,1:].square().sum(-1).reshape_as(old)).sqrt()
            tau = torch.maximum(tau,t['fr'].mid*.1)
            newtau = (1-rate)*old+rate*tau
            shift = (mu-t['fc'].mid) / (2*newtau).clamp_min(1e-12)
            if recenter:
                proposal['shifts'][i] = proposal['shifts'].get(i,0.)*(1-rate)+rate*shift
            proposal[i] = (newtau,
                           (1-rate)*prev.clamp(0.,1.)+rate*(mu>=0).double())
    return verified
