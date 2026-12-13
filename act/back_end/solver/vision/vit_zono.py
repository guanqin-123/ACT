"""Correlated root bounds for the two fixed VNN-COMP 2026 ViT graphs.

A form has shape [1 + n_errors, tokens, channels]. Row 0 is its center.
Each other row multiplies a common variable in [-1,1]. New errors always
append columns in the error basis, including on both sides of a skip.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from act.back_end.layer_util import AttentionLayout
from ..attention_zono import attention, diagonal_generators as _diag, generator_radius as _rad

if TYPE_CHECKING:
    from act.front_end.vnnlib_loader.vision_models import ViTWeights

SCORE_SCALE = 0.25


def _aff(x, weight, bias):
    z = x @ weight
    z[0] += bias
    return z


def _plus(x, y):
    z = y.clone()
    z[:len(x)] += x
    return z


def _relu(x):
    r = _rad(x)
    lo, hi = x[0] - r, x[0] + r
    mixed = (lo < 0) & (hi > 0)
    slope = torch.where(mixed, hi / torch.where(mixed, 2*r, 1.), (lo >= 0).to(x.dtype))
    gap = torch.where(mixed, -lo * slope * .5, 0.)
    z = x * slope
    z[0] += gap
    return torch.cat((z, _diag(gap)))


class VisionTransformer:
    def __init__(self, model: ViTWeights):
        self.digest = model.digest
        self.k, self.depth = model.patch_size, model.depth
        self.layout = AttentionLayout((32 // self.k) ** 2 + 1, 3, 16)
        self.w, self.mat, self.eps = model.tensors, model.projections, model.epsilon

    def norm(self, z, name):
        w = self.w
        scale = w[name+'weight'] / (w[name+'running_var'] + self.eps).sqrt()
        out = z * scale
        out[0] += w[name+'bias'] - scale * w[name+'running_mean']
        return out

    def patch(self, center, radius):
        w, k = self.w, self.k
        tokens = self.layout.tokens - 1
        weight = w['0.projection.weight'].flatten(1).T
        c = F.unfold(center, k, stride=k).transpose(1,2) @ weight + w['0.projection.bias']
        c = torch.cat((w['0.cls_token'].view(1,1,self.layout.width), c), 1) + w['0.positions']
        if radius is None:
            return c
        r = F.unfold(radius, k, stride=k).transpose(1,2)[0]
        v = r[:,:,None] * weight
        co = torch.eye(tokens, device=c.device, dtype=c.dtype)[:,None,:,None] * v[:,:,None,:]
        return torch.cat((c, F.pad(co.reshape(-1,tokens,self.layout.width), (0,0,1,0))))

    def forward(self, center, radius=None, trace=None, tape=None):
        w = self.w
        x = self.patch(center, radius)
        for i in range(self.depth):
            state = {} if tape is not None else None
            a = f'1.{i}.0.fn.'
            b = f'1.{i}.1.fn.'
            m = self.mat[6*i:6*i+6]
            h = self.norm(x, a+'0.norm.')
            q,k,v = [self.layout.split(_aff(h, m[j], w[a+'1.'+name+'.bias']))
                     for j,name in enumerate(('query','key','value'))]
            if radius is None:
                y = (SCORE_SCALE * (q@k.transpose(-1,-2))).softmax(-1) @ v
            else:
                y = attention(q, k, v, scale=SCORE_SCALE, tight=self.k == 16,
                              trace=trace, tape=state)
            del q,k,v,h
            x = _plus(x, _aff(self.layout.join(y), m[3], w[a+'1.out.bias']))
            del y
            z = _aff(self.norm(x,b+'0.norm.'), m[4], w[b+'1.0.bias'])
            if tape is not None:
                fr = _rad(z)
                if i == self.depth-1 and self.k == 16:
                    # Recompute the last FF input support with V projected
                    # through the affine layers before taking absolute values.
                    a_ff = m[3] @ (self._scale(b+'0.norm.')[:,None]*m[4])
                    aw = a_ff.reshape(self.layout.heads, self.layout.head_dim, -1)
                    proj = (state['vnoise'] @ aw[:,None]).abs().sum(2)
                    ev = (state['rp'] @ proj).sum(0)
                    old = (state['err'] @ aw.abs()).sum(0)
                    fr = fr - old + torch.minimum(old,ev) + 1e-12
                state.update(fc=z[0].clone(), fr=fr)
                if self.k==16:
                    state['fg'] = z[1:]
                tape.append(state)
            z = z.relu() if radius is None else _relu(z)
            if tape is not None:
                state.update(zc=z[0].clone())
            x = _plus(x, _aff(z, m[5], w[b+'1.3.bias']))
            del z
        return _aff(self.norm(x.mean(1),'2.1.'), w['2.2.weight'].T, w['2.2.bias'])

    def bounds(self, lo, hi, label, rivals, trace=None):
        if (lo.shape != (1,3,32,32) or lo.shape != hi.shape or lo.dtype != torch.float64 or
                hi.dtype != lo.dtype or not bool((lo <= hi).all())):
            raise ValueError('invalid input')
        z = self.forward((hi + lo)*.5, (hi-lo)*.5, trace)
        diff = z[:,label,None] - z[:,rivals]
        return diff[0] - _rad(diff)

    def _scale(self, name):
        w = self.w
        return w[name+'weight'] / (w[name+'running_var'] + self.eps).sqrt()

    def backward(self, tape, weights, alphas, center, radius, details=None, omega=None):
        # Every form is centered at its own propagated anchor. Affine maps
        # consequently need no bias correction. Account for ReLU offsets below.
        size = self.layout.tokens
        a = (weights * self._scale('2.1.'))[:,None,:].expand(-1,size,-1) / size
        value = center
        for i in reversed(range(self.depth)):
            t = tape[i]
            m = self.mat[6*i:6*i+6]
            b = a @ m[5].T
            c, r = t['fc'], t['fr']
            l, u = c-r, c+r
            mixed = (l < 0) & (u > 0)
            sec = u / torch.where(mixed, 2*r, 1.)
            slope = torch.where(mixed, torch.where(b >= 0, alphas[i], sec), (l>=0).double())
            shift = torch.where(mixed & (b<0), -sec * l, 0.)
            offset = (b*(slope*c + shift - t['zc'])).sum((1,2))
            value = value + offset
            a = a + ((b*slope) @ m[4].T) * self._scale(f'1.{i}.1.fn.0.norm.')
            d = self.layout.split(a @ m[3].T)
            q,k,v,p = t['q'],t['k'],t['v'],t['p']
            # Joint bound on the error vector of a query, with its value
            # projection taken in the actual objective direction.
            dv = d @ v.transpose(-1,-2)
            dv = dv - (dv*p).sum(-1,keepdim=True)
            av = p.transpose(-1,-2) @ d
            correction = 0.
            if 'vnoise' in t:
                # Directional McCormick relaxation of delta_p * (d @ delta_v).
                # At omega=0 this is the midpoint bound with correlated V.
                # For omega in [-1,1] take a convex mixture of both lower planes.
                n = t['vnoise']
                proj = torch.einsum('mhif,hjnf->mhijn',d,n).abs().sum(-1)
                ev = (proj*t['rp']).sum((1,2,3))
                if omega is not None:
                    om = omega[i].clamp(-1,1)
                    av = av + (om*t['rp']).transpose(-1,-2) @ d
                    extra = om * proj
                    extra = extra - (extra*p).sum(-1,keepdim=True)
                    correction = (extra*t['bias']).sum((1,2,3))
                    dv = dv + extra
            else:
                ev = (d.abs()*t['err']).sum((1,2,3))
            ep = (dv.abs()*t['e']).sum((1,2,3)) - correction
            value = value - ep - ev
            if details is not None:
                details.append([float(s[0]) for s in (offset,ep,ev)])
            ds = SCORE_SCALE * p * dv * t['use']
            h = [(self.layout.join(z) @ w.T)
                 for z,w in zip((ds @ k, ds.transpose(-1,-2) @ q, av),m[:3])]
            a = a + (h[0]+h[1]+h[2]) * self._scale(f'1.{i}.0.fn.0.norm.')
        dx = a[:,1:] @ self.w['0.projection.weight'].flatten(1)
        return value - (dx.abs()*radius).sum((1,2)), dx

    @staticmethod
    def _validate_property(lo, hi, label, rivals):
        if (lo.shape!=(1,3,32,32) or hi.shape!=lo.shape or lo.dtype!=torch.float64 or hi.dtype!=lo.dtype
                or not bool((torch.isfinite(lo)&torch.isfinite(hi)&(lo<=hi)).all())
                or not 0<=label<10 or not rivals or any(j==label or not 0<=j<10 for j in rivals)):
            raise ValueError("invalid ViT property")

    def certify(self, lo, hi, label, rivals, deadline):
        """Only interval replay can certify a margin. The runner checks coverage."""
        from .vit_replay import check

        self._validate_property(lo, hi, label, rivals)
        return check(self, lo, hi, label, rivals, deadline, level=3)

    def candidate_bounds(self, lo, hi, label, rivals, deadline, level=2, steps=24):
        """Floating-point diagnostics for the original optimization levels 0–2."""
        import time

        self._validate_property(lo, hi, label, rivals)
        if level not in (0, 1, 2):
            raise ValueError("candidate levels are 0, 1 and 2")
        tape = []
        radius = (hi-lo)*.5
        z = self.forward((hi+lo)*.5,radius,tape=tape)
        diff = z[:,label,None] - z[:,rivals]
        best = diff[0] - _rad(diff)
        stats = dict(zono=best.tolist(), iterations=0, certified=False)
        ids = torch.nonzero(best <= 1e-5).flatten()
        if level == 0 or not len(ids):
            return best, stats
        w = self.w['2.2.weight']
        weights = w[label,None] - w[[rivals[j] for j in ids.tolist()]]
        center = diff[0,ids]
        rr = F.unfold(radius,self.k,stride=self.k).transpose(1,2)
        init = []
        for t in tape:
            c, r = t['fc'],t['fr']
            init.append(((c+r)/(2*r).clamp(min=1e-30)).clamp(0,1))
        slopes = torch.stack(init)[:,None].expand(-1,len(ids),-1,-1).clone()
        slopes.requires_grad_(True)
        omega = None
        params = [slopes]
        if level >= 2 and self.k == 16:
            shape = (self.depth, len(ids), self.layout.heads, self.layout.tokens, self.layout.tokens)
            omega = slopes.new_zeros(shape, requires_grad=True)
            params.append(omega)
        opt = torch.optim.Adam(params, lr=.3, foreach=False)
        for it in range(steps if level < 2 or self.k!=8 else 4):
            if time.monotonic() >= deadline:
                break
            opt.zero_grad(set_to_none=True)
            lb, _ = self.backward(tape,weights,slopes,center,rr,omega=omega)
            best[ids] = torch.maximum(best[ids],lb.detach())
            stats['iterations'] = it+1
            if not it:
                stats['projected'] = best.tolist()
            if bool((best>1e-5).all()):
                break
            (-lb.sum()).backward()
            opt.param_groups[0]['lr'] = .35*.88**it
            opt.step()
            with torch.no_grad():
                slopes.clamp_(0,1)
                if omega is not None:
                    omega.clamp_(-1,1)
        if level >= 2 and self.k == 8:
            stats['alpha'] = best.tolist()
            stats['faces'] = {}
            for j in torch.nonzero(best <= 1e-5).flatten().tolist():
                v, rec = self.reduce_face(lo,hi,label,rivals[j],tape,deadline)
                stats['faces'][str(rivals[j])] = rec
                if v is not None:
                    best[j] = torch.maximum(best[j], v)
        return best, stats

    def reduce_face(self, lo, hi, label, rival, tape, deadline):
        import time
        w = self.w['2.2.weight']
        weights = (w[label] - w[rival])[None,:]
        best, rec = None, []
        for step in range(10):
            if time.monotonic()+.35 >= deadline:
                break
            c, r = self.gradient_bounds(tape, weights)
            # Each selected coordinate is monotone everywhere on this box.
            # Simultaneously move to the minimizing face. Repeat there.
            fold = lambda z: F.fold(z.transpose(1,2),(32,32),self.k,stride=self.k)
            low, high = fold(c-r), fold(c+r)
            lower = torch.where(high < -1e-10, hi, lo)
            upper = torch.where(low > 1e-10, lo, hi)
            if torch.equal(lower,lo) and torch.equal(upper,hi):
                break
            lo, hi = lower, upper
            tape = []
            z = self.forward((hi+lo)*.5, (hi-lo)*.5, tape=tape)
            d = z[:,label]-z[:,rival]
            lb = d[0] - d[1:].abs().sum()
            rec.append([int((lo<hi).sum()),float(lb)])
            best = lb if best is None else torch.maximum(best,lb)
            if best > 1e-5:
                break
        return best, rec

    def gradient_bounds(self, tape, weights):
        """Interval adjoints on the full box, including all ReLU subgradients."""
        size = self.layout.tokens
        a = (weights * self._scale('2.1.'))[:,None,:].expand(-1,size,-1) / size
        r = torch.zeros_like(a)
        def prod(c, cr, d, dr):
            return (c @ d, cr @ (d.abs()+dr) + c.abs() @ dr)
        for i in reversed(range(self.depth)):
            t = tape[i]
            m = self.mat[6*i:6*i+6]
            b, br = a @ m[5].T, r @ m[5].T.abs()
            c, rad = t['fc'], t['fr']
            lb, ub = c-rad, c+rad
            # At kinks include both derivatives.
            low = torch.where(ub<0,0.,torch.where(lb>0,b-br,(b-br).clamp_max(0)))
            high = torch.where(ub<0,0.,torch.where(lb>0,b+br,(b+br).clamp_min(0)))
            s = self._scale(f'1.{i}.1.fn.0.norm.')
            a = a + (((low + high)*.5) @ m[4].T) * s
            r = r + (((high - low)*.5) @ m[4].T.abs()) * s.abs()
            d = self.layout.split(a @ m[3].T)
            dr = self.layout.split(r @ m[3].T.abs())
            q,k,v,p = t['q'],t['k'],t['v'],t['p']
            rq,rk,rv,rp = t['rq'],t['rk'],t['rv'],t['rp']
            dv = v[:,None] - (p@v)[:,:,None]
            dvr = rv[:,None] + t['yr'][:,:,None]
            c = (d[:,:,:,None,:] * dv).sum(-1)
            cr = (dr[:,:,:,None,:]*(dv.abs()+dvr) + d[:,:,:,None,:].abs()*dvr).sum(-1)
            ds = SCORE_SCALE * p * c
            dsr = SCORE_SCALE * (rp*(c.abs()+cr)+p*cr)
            h = (prod(ds,dsr,k,rk),prod(ds.transpose(-1,-2),dsr.transpose(-1,-2),q,rq),
                 prod(p.transpose(-1,-2),rp.transpose(-1,-2),d,dr))
            s = self._scale(f'1.{i}.0.fn.0.norm.')
            for (dc,rd),w in zip(h,m[:3]):
                a = a + (self.layout.join(dc) @ w.T) * s
                r = r + (self.layout.join(rd) @ w.T.abs()) * s.abs()
        w = self.w['0.projection.weight'].flatten(1)
        return a[:,1:]@w, r[:,1:]@w.abs()
