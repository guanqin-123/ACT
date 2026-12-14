"""Correlated candidate bounds for patch encoders.

A form has shape [1 + n_errors, tokens, channels]. Row 0 is its center.
Each other row multiplies a common variable in [-1,1]. New errors always
append columns in the error basis, including on both sides of a skip.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .transformer import CANDIDATE_SIGN_GUARD, VIT_GUARD, Normalization, PatchEncoder
from ..attention_zono import attention, diagonal_generators as _diag, generator_radius as _rad

if TYPE_CHECKING:
    from act.front_end.vnnlib_loader.vision_models import ViTWeights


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
    def __init__(self, model: ViTWeights | PatchEncoder):
        """Pinned front ends and standalone encoders share the same operator path."""
        if isinstance(model, PatchEncoder):
            self.params = model
            self.digest, self.w, self.mat = None, {}, ()
        else:
            self.params = model.encoder()
            # Compatibility for callers inspecting the original exporter tensors.
            self.digest, self.w, self.mat = model.digest, model.tensors, model.projections
        self.params.validate()
        self.layout = self.params.layout
        self.k, self.depth = self.params.patch_size, len(self.params.blocks)
        self.eps = self.params.epsilon

    def norm(self, z, name):
        norm = Normalization.resolve(name, self.w)
        scale = self._scale(norm)
        out = z * scale
        out[0] += norm.bias - scale * norm.mean
        return out

    def patch(self, center, radius):
        model = self.params
        tokens = self.layout.tokens - 1
        weight = model.patch_weight.flatten(1).T
        c = model.unfold(center) @ weight + model.patch_bias
        c = torch.cat((model.cls_token.view(1,1,self.layout.width), c), 1) + model.positions
        if radius is None:
            return c
        r = model.unfold(radius)[0]
        v = r[:,:,None] * weight
        co = torch.eye(tokens, device=c.device, dtype=c.dtype)[:,None,:,None] * v[:,:,None,:]
        return torch.cat((c, F.pad(co.reshape(-1,tokens,self.layout.width), (0,0,1,0))))

    def forward(self, center, radius=None, trace=None, tape=None):
        model = self.params
        x = self.patch(center, radius)
        for i, block in enumerate(model.blocks):
            state = {} if tape is not None else None
            h = self.norm(x, block.attention_norm)
            q,k,v = [self.layout.split(_aff(h, *projection)) for projection in block.qkv]
            if radius is None:
                y = (self.params.score_scale * (q@k.transpose(-1,-2))).softmax(-1) @ v
            else:
                y = attention(q, k, v, scale=self.params.score_scale, tight=self.params.tight,
                              trace=trace, tape=state)
            del q,k,v,h
            x = _plus(x, _aff(self.layout.join(y), *block.output))
            del y
            z = _aff(self.norm(x, block.mlp_norm), *block.expand)
            if tape is not None:
                fr = _rad(z)
                if i == self.depth-1 and self.params.tight:
                    # Recompute the last FF input support with V projected
                    # through the affine layers before taking absolute values.
                    a_ff = block.output.weight @ (self._scale(block.mlp_norm)[:,None]*block.expand.weight)
                    aw = a_ff.reshape(self.layout.heads, self.layout.head_dim, -1)
                    proj = (state['vnoise'] @ aw[:,None]).abs().sum(2)
                    ev = (state['rp'] @ proj).sum(0)
                    old = (state['err'] @ aw.abs()).sum(0)
                    fr = fr - old + torch.minimum(old,ev) + 1e-12
                state.update(fc=z[0].clone(), fr=fr)
                if self.params.tight:
                    state['fg'] = z[1:]
                tape.append(state)
            z = z.relu() if radius is None else _relu(z)
            if tape is not None:
                state.update(zc=z[0].clone())
            x = _plus(x, _aff(z, *block.reduce))
            del z
        return _aff(self.norm(x.mean(1), model.final_norm), model.classifier.T, model.bias)

    def bounds(self, lo, hi, label, rivals, trace=None):
        self._validate_property(lo, hi, label, rivals)
        z = self.forward((hi + lo)*.5, (hi-lo)*.5, trace)
        diff = z[:,label,None] - z[:,rivals]
        return diff[0] - _rad(diff)

    def _scale(self, name):
        norm = Normalization.resolve(name, self.w)
        return norm.weight / (norm.variance + self.eps).sqrt()

    def backward(self, tape, weights, alphas, center, radius, details=None, omega=None):
        # Every form is centered at its own propagated anchor. Affine maps
        # consequently need no bias correction. Account for ReLU offsets below.
        size = self.layout.tokens
        a = (weights * self._scale(self.params.final_norm))[:,None,:].expand(-1,size,-1) / size
        value = center
        for i in reversed(range(self.depth)):
            t = tape[i]
            block = self.params.blocks[i]
            b = a @ block.reduce.weight.T
            c, r = t['fc'], t['fr']
            l, u = c-r, c+r
            mixed = (l < 0) & (u > 0)
            sec = u / torch.where(mixed, 2*r, 1.)
            slope = torch.where(mixed, torch.where(b >= 0, alphas[i], sec), (l>=0).double())
            shift = torch.where(mixed & (b<0), -sec * l, 0.)
            offset = (b*(slope*c + shift - t['zc'])).sum((1,2))
            value = value + offset
            a = a + ((b*slope) @ block.expand.weight.T) * self._scale(block.mlp_norm)
            d = self.layout.split(a @ block.output.weight.T)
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
            ds = self.params.score_scale * p * dv * t['use']
            h = [(self.layout.join(z) @ projection.weight.T)
                 for z,projection in zip((ds @ k, ds.transpose(-1,-2) @ q, av),block.qkv)]
            a = a + (h[0]+h[1]+h[2]) * self._scale(block.attention_norm)
        dx = a[:,1:] @ self.params.patch_weight.flatten(1)
        return value - (dx.abs()*radius).sum((1,2)), dx

    def _validate_property(self, lo, hi, label, rivals):
        classes = self.params.classifier.shape[0]
        if (lo.shape != self.params.image_shape or hi.shape != lo.shape
                or lo.dtype != torch.float64 or hi.dtype != lo.dtype
                or lo.device != self.params.patch_weight.device or hi.device != lo.device
                or not bool((torch.isfinite(lo) & torch.isfinite(hi) & (lo <= hi)).all())
                or type(label) is not int or not 0 <= label < classes or not rivals
                or any(type(j) is not int or j == label or not 0 <= j < classes for j in rivals)
                or len(set(rivals)) != len(rivals)):
            raise ValueError("invalid ViT property")

    def certify(self, lo, hi, label, rivals, deadline):
        """Only interval replay can certify a margin. The runner checks coverage."""
        from .vit_replay import check

        self._validate_property(lo, hi, label, rivals)
        return check(self, lo, hi, label, rivals, deadline)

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
        ids = torch.nonzero(best <= VIT_GUARD).flatten()
        if level == 0 or not len(ids):
            return best, stats
        w = self.params.classifier
        weights = w[label,None] - w[[rivals[j] for j in ids.tolist()]]
        center = diff[0,ids]
        rr = self.params.unfold(radius)
        init = []
        for t in tape:
            c, r = t['fc'],t['fr']
            init.append(((c+r)/(2*r).clamp(min=1e-30)).clamp(0,1))
        slopes = torch.stack(init)[:,None].expand(-1,len(ids),-1,-1).clone()
        slopes.requires_grad_(True)
        omega = None
        params = [slopes]
        if level >= 2 and self.params.tight:
            shape = (self.depth, len(ids), self.layout.heads, self.layout.tokens, self.layout.tokens)
            omega = slopes.new_zeros(shape, requires_grad=True)
            params.append(omega)
        opt = torch.optim.Adam(params, lr=.3, foreach=False)
        for it in range(steps if level < 2 or self.params.tight else 4):
            if time.monotonic() >= deadline:
                break
            opt.zero_grad(set_to_none=True)
            lb, _ = self.backward(tape,weights,slopes,center,rr,omega=omega)
            best[ids] = torch.maximum(best[ids],lb.detach())
            stats['iterations'] = it+1
            if not it:
                stats['projected'] = best.tolist()
            if bool((best>VIT_GUARD).all()):
                break
            (-lb.sum()).backward()
            opt.param_groups[0]['lr'] = .35*.88**it
            opt.step()
            with torch.no_grad():
                slopes.clamp_(0,1)
                if omega is not None:
                    omega.clamp_(-1,1)
        if level >= 2 and not self.params.tight:
            stats['alpha'] = best.tolist()
            stats['faces'] = {}
            for j in torch.nonzero(best <= VIT_GUARD).flatten().tolist():
                v, rec = self.reduce_face(lo,hi,label,rivals[j],tape,deadline)
                stats['faces'][str(rivals[j])] = rec
                if v is not None:
                    best[j] = torch.maximum(best[j], v)
        return best, stats

    def reduce_face(self, lo, hi, label, rival, tape, deadline):
        import time
        w = self.params.classifier
        weights = (w[label] - w[rival])[None,:]
        best, rec = None, []
        for _ in range(10):
            if time.monotonic()+.35 >= deadline:
                break
            c, r = self.gradient_bounds(tape, weights)
            # Each selected coordinate is monotone everywhere on this box.
            # Simultaneously move to the minimizing face. Repeat there.
            fold = self.params.fold
            low, high = fold(c-r), fold(c+r)
            lower = torch.where(high < -CANDIDATE_SIGN_GUARD, hi, lo)
            upper = torch.where(low > CANDIDATE_SIGN_GUARD, lo, hi)
            if torch.equal(lower,lo) and torch.equal(upper,hi):
                break
            lo, hi = lower, upper
            tape = []
            z = self.forward((hi+lo)*.5, (hi-lo)*.5, tape=tape)
            d = z[:,label]-z[:,rival]
            lb = d[0] - d[1:].abs().sum()
            rec.append([int((lo<hi).sum()),float(lb)])
            best = lb if best is None else torch.maximum(best,lb)
            if best > VIT_GUARD:
                break
        return best, rec

    def gradient_bounds(self, tape, weights):
        """Interval adjoints on the full box, including all ReLU subgradients."""
        size = self.layout.tokens
        a = (weights * self._scale(self.params.final_norm))[:,None,:].expand(-1,size,-1) / size
        r = torch.zeros_like(a)
        def prod(c, cr, d, dr):
            return (c @ d, cr @ (d.abs()+dr) + c.abs() @ dr)
        for i in reversed(range(self.depth)):
            t = tape[i]
            block = self.params.blocks[i]
            b, br = a @ block.reduce.weight.T, r @ block.reduce.weight.T.abs()
            c, rad = t['fc'], t['fr']
            lb, ub = c-rad, c+rad
            # At kinks include both derivatives.
            low = torch.where(ub<0,0.,torch.where(lb>0,b-br,(b-br).clamp_max(0)))
            high = torch.where(ub<0,0.,torch.where(lb>0,b+br,(b+br).clamp_min(0)))
            s = self._scale(block.mlp_norm)
            a = a + (((low + high)*.5) @ block.expand.weight.T) * s
            r = r + (((high - low)*.5) @ block.expand.weight.T.abs()) * s.abs()
            d = self.layout.split(a @ block.output.weight.T)
            dr = self.layout.split(r @ block.output.weight.T.abs())
            q,k,v,p = t['q'],t['k'],t['v'],t['p']
            rq,rk,rv,rp = t['rq'],t['rk'],t['rv'],t['rp']
            dv = v[:,None] - (p@v)[:,:,None]
            dvr = rv[:,None] + t['yr'][:,:,None]
            c = (d[:,:,:,None,:] * dv).sum(-1)
            cr = (dr[:,:,:,None,:]*(dv.abs()+dvr) + d[:,:,:,None,:].abs()*dvr).sum(-1)
            ds = self.params.score_scale * p * c
            dsr = self.params.score_scale * (rp*(c.abs()+cr)+p*cr)
            h = (prod(ds,dsr,k,rk),prod(ds.transpose(-1,-2),dsr.transpose(-1,-2),q,rq),
                 prod(p.transpose(-1,-2),rp.transpose(-1,-2),d,dr))
            s = self._scale(block.attention_norm)
            for (dc,rd),projection in zip(h,block.qkv):
                a = a + (self.layout.join(dc) @ projection.weight.T) * s
                r = r + (self.layout.join(rd) @ projection.weight.T.abs()) * s.abs()
        w = self.params.patch_weight.flatten(1)
        return a[:,1:]@w, r[:,1:]@w.abs()
