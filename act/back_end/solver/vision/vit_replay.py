"""Interval proof replay for real-valued ViT margin bounds.

The search can suggest arbitrary slopes or split axes. No network evaluation
at a finite set of test points is involved in any of these proof rules.
"""
import time
import math
import torch
from .transformer import MAX_FACE_REDUCTIONS, VIT_GUARD, Normalization
from .vit_interval import Ball, cat, fresh, _add, _aff, _attention, _rad, _relu
from .vit_surrogate import _gates, checked_leaves, fallback


class Replay:
    def __init__(self,net):
        self.params = net.params.intervals()
        self.layout = self.params.layout
        self.k, self.depth = self.params.patch_size, len(self.params.blocks)
        self.w = {k:Ball(v) for k,v in net.w.items()}
        self.eps = self.params.epsilon
        self.scales = {}

    @staticmethod
    def proposal(tape):
        """Isolate the candidate optimizer from the interval proof state."""
        return [dict({k: v.mid.clone() for k, v in t.items()}, use=1.) for t in tape]

    def _scale(self,name):
        norm = Normalization.resolve(name, self.w)
        if norm not in self.scales:
            self.scales[norm] = norm.weight / (norm.variance + self.eps).sqrt()
        return self.scales[norm]

    def norm(self,x,name):
        norm = Normalization.resolve(name, self.w)
        scale = self._scale(norm)
        bias = norm.bias - scale * norm.mean
        z = x*scale
        return cat((z[:1]+bias,z[1:]))

    def patch(self, lo, hi, *, sparse=False):
        """Only exactly fixed coordinates may be omitted on a reduced face."""
        model = self.params
        box = Ball.endpoints(model.unfold(lo), model.unfold(hi))
        radius = Ball(box.rad)
        weight = model.patch_weight.flatten(1).T
        c = Ball(box.mid) @ weight + model.patch_bias
        tokens, width = self.layout.tokens, self.layout.width
        c = cat((model.cls_token.reshape(1, 1, width), c), 1) + model.positions
        if sparse:
            token, variable = torch.nonzero(box.rad[0], as_tuple=True)
            values = radius[0, token, variable, None] * weight[variable]
            i = torch.arange(len(token), device=token.device)
            mid = box.mid.new_zeros(len(token), tokens, width)
            rad = torch.zeros_like(mid)
            mid[i, 1+token] = values.mid
            rad[i, 1+token] = values.rad
            g = Ball(mid, rad)
        else:
            eye = torch.eye(tokens, device=lo.device, dtype=lo.dtype)[1:,None,:,None]
            g = ((radius[0,:,:,None]*weight)[:,:,None,:]*eye).reshape(-1, tokens, width)
        return cat((c, g)), radius

    def forward(self, lo, hi, *, phase=None):
        """Replay the original encoder or a whole-box affine-gate extension."""
        model = self.params
        if phase is not None and (
                model.tight or tuple(phase.shape) != model.gate_shape
                or phase.dtype != torch.int8 or phase.device != lo.device
                or not bool(((phase >= -1) & (phase <= 1)).all())):
            raise ValueError("incompatible gate extension")
        x, radius = self.patch(lo, hi, sparse=phase is not None)
        tape = []
        for i, block in enumerate(model.blocks):
            h = self.norm(x, block.attention_norm)
            q,k,v = [self.layout.split(_aff(h, *projection)) for projection in block.qkv]
            y,t = _attention(q, k, v, model.tight, scale=model.score_scale)
            del q,k,v,h
            x = _add(x, _aff(self.layout.join(y), *block.output))
            del y
            z = _aff(self.norm(x, block.mlp_norm), *block.expand)
            if phase is None:
                t.update(fc=z[0], fr=Ball(_rad(z).hi))
            if model.tight:
                t['fg'] = z[1:]
                if i == self.depth-1:
                    aw = block.output.weight @ (self._scale(block.mlp_norm)[:,None]*block.expand.weight)
                    aw = aw.reshape(self.layout.heads, self.layout.head_dim, -1)
                    proj = (t['vnoise'] @ aw[:,None]).abs().sum(2)
                    ev = (t['rp'] @ proj).sum(0)
                    start = 1+len(t['qgen'])
                    # One probability generator per head/query/key triple
                    # separates the original columns from product errors.
                    stop = start + t["p"].mid.numel()
                    prob = z[start:stop].abs().sum(0)
                    residual = (prob+ev).hi
                    t['fr'] = Ball((z[1:start].abs().sum(0)+residual).hi)
                    t['fg'] = cat((z[1:start],fresh(residual)))
            if phase is None:
                z = _relu(z)
                t['zc'] = z[0]
            else:
                z = _gates(z, phase[i], t)
            tape.append(t)
            x = _add(x,_aff(z, *block.reduce))
            del z
        return _aff(self.norm(x.sum(1)/self.layout.tokens, model.final_norm),
                    model.classifier.T, model.bias), tape, radius

    def dual(self,tape,weights,center,radius,alpha,phases=None,omega=None):
        """Bound each signed margin on its whole face or selected ReLU region."""
        n = self.layout.tokens
        a = (weights*self._scale(self.params.final_norm))[:,None,:]*alpha.new_ones((len(alpha),n,1))/n
        value = center
        for i in reversed(range(self.depth)):
            t = tape[i]
            block = self.params.blocks[i]
            b = a @ block.reduce.weight.T
            c,r = t['fc'],t['fr']
            l,u = (c-r).lo,(c+r).hi
            mixed = (l<0)&(u>0)
            sec = torch.where(mixed,u/torch.where(mixed,u-l,1.),(l>=0).double()).clamp(0,1)
            shift = torch.where(mixed,torch.maximum((Ball(sec)*(-l)).hi,((1-Ball(sec))*u).hi),0.)
            lower = torch.where(mixed,alpha[:,i].clamp(0,1),sec)
            if phases is not None:
                ph = phases[:,i].to(sec.dtype)
                fixed = (ph>=0)&mixed
                sec = torch.where(fixed,ph,sec)
                lower = torch.where(fixed,ph,lower)
                shift = torch.where(fixed,0.,shift)
            pos, neg = b.clamp_min(0), b.clamp_max(0)
            coef = pos*lower+neg*sec
            value = value + (coef*c+neg*shift-b*t['zc']).sum((1,2))
            a = a + ((coef @ block.expand.weight.T)*self._scale(block.mlp_norm))
            d = self.layout.split(a @ block.output.weight.T)
            if self.params.tight:
                value = value - (Ball(d.rad)*t['yr']).sum((1,2,3))
                d = Ball(d.mid)
            q,k,v,p = t['q'],t['k'],t['v'],t['p']
            dv = d @ v.transpose(-1,-2)
            dv = dv - (dv*p).sum(-1,True)
            av = p.transpose(-1,-2) @ d
            if self.params.tight:
                # Project each V generator into the scalar objective before
                # applying the two lower McCormick planes on deviations.
                vn = t['vnoise']
                projected = (d[:,:,None] @ vn.transpose(-1,-2)).abs().sum(-1).transpose(-1,-2)
                proj = Ball(projected.hi)
                ev = (proj*t['rp']).sum((1,2,3))
                if omega is not None:
                    om = Ball(omega[:,i].clamp(-1,1))
                    av = av + (om*t['rp']).transpose(-1,-2) @ d
                    extra = om*proj
                    extra = extra - (extra*p).sum(-1,True)
                    value = value + (extra*t['bias']).sum((1,2,3))
                    dv = dv+extra
            else:
                ev = (d.abs()*t['err']).sum((1,2,3))
            value = value - (dv.abs()*t['e']).sum((1,2,3)) - ev
            ds = p*dv*self.params.score_scale
            h = []
            routes = (ds @ k, ds.transpose(-1,-2) @ q, av)
            for route, projection, key in zip(routes, block.qkv, ("rq", "rk", "rv"), strict=True):
                z = route
                if self.params.tight:
                    value = value - (Ball(z.rad)*t[key]).sum((1,2,3))
                    z = Ball(z.mid)
                h.append(self.layout.join(z) @ projection.weight.T)
            a = a + (h[0]+h[1]+h[2])*self._scale(block.attention_norm)
        dx = a[:,1:] @ self.params.patch_weight.flatten(1)
        return (value-(dx.abs()*radius).sum((1,2))).lo

    def check_tree(self,levels,tape,weights,center,radius):
        """Reconstruct every branch and ignore all claimed leaf bounds."""
        return checked_leaves(self, levels, tape, weights, center, radius)[2].min()

    def short(self,net,lo,hi,label,rival,root,deadline):
        from .vit_quad_check import quadratic
        z,tape,radius = root
        weights = self.params.classifier[label]-self.params.classifier[rival]
        center = z[0,label]-z[0,rival]
        records = {}
        guess = self.proposal(tape)
        alpha = torch.stack([((t['fc']+t['fr'])/(2*t['fr']).clamp_min(1e-30)).clamp(0,1)
                             for t in guess])[:,None]
        omegas = alpha.new_zeros((self.depth, 1, *tape[0]["p"].shape))
        def check_slopes(slopes, omega):
            lb = self.dual(tape,weights[None],center,radius,slopes.transpose(0,1),
                           omega=omega.transpose(0,1))
            if lb.shape!=(1,) or not bool(torch.isfinite(lb).all()):
                raise ArithmeticError('invalid dual bound')
            return float(lb[0])
        best = check_slopes(alpha,omegas)
        records['projected'] = best
        if best<=VIT_GUARD and time.monotonic()+1.<deadline:
            with torch.enable_grad():
                params = [alpha.requires_grad_(True),omegas.requires_grad_(True)]
                opt = torch.optim.Adam(params,lr=.35,foreach=False)
                high = -float('inf')
                for i in range(24):
                    if time.monotonic()+1.>=deadline:
                        break
                    opt.zero_grad(set_to_none=True)
                    obj,_ = net.backward(guess,weights.mid[None],alpha,center.mid[None],radius.mid,omega=omegas)
                    if float(obj.detach()[0])>high:
                        high = float(obj.detach()[0])
                        choices = [x.detach().clone() for x in params]
                    if high>.01:
                        break
                    (-obj.sum()).backward()
                    opt.param_groups[0]['lr'] = .35*.88**i
                    opt.step()
                    with torch.no_grad():
                        alpha.clamp_(0,1)
                        omegas.clamp_(-1,1)
            if high>-float('inf'):
                records['mccormick'] = check_slopes(*choices)
                best = max(best,records['mccormick'])
        if best<=VIT_GUARD and time.monotonic()+1.<deadline:
            records['quadratic'] = float(quadratic(self,tape,weights,center,radius[0]))
            best = max(best,records['quadratic'])
        if best<=VIT_GUARD and time.monotonic()+2.<deadline:
            from .vit_quad_check import tighten_last
            tight, count = tighten_last(self,tape,weights,deadline-2.)
            records['tightened'] = count
            from .vit_quad_check import optimize_cut
            adaptive = optimize_cut(self,tight,weights,center,radius[0],deadline)
            records['adaptive'] = adaptive
            if adaptive:
                best = max(best,max(adaptive))
            if best<=VIT_GUARD and time.monotonic()+1.5<deadline:
                value = float(quadratic(self,tight,weights,center,radius[0],.45,joint=True))
                records['joint'] = value
                best = max(best,value)
            if best<=VIT_GUARD and time.monotonic()+2.<deadline:
                shifted = optimize_cut(self,tight,weights,center,radius[0],deadline,steps=16,recenter=True)
                records['recentered'] = shifted
                if shifted:
                    best = max(best,max(shifted))
        from .vit_lift import supports_lift
        if best<=VIT_GUARD and time.monotonic()+3.<deadline and supports_lift(self.params):
            from .vit_lift_check import refine
            value,proof = refine(self,net,lo,hi,label,rival,tape,deadline-1.)
            records['lifted'] = proof
            if value is not None:
                best = max(best,value)
        return best,records

    def faces(self,net,lo,hi,label,rival,root,deadline):
        from . import vit_face_check
        from .vit_faces import _split
        weights = (self.params.classifier[label]-self.params.classifier[rival])[None]
        stats = dict(faces=[],cases=[])
        z,tape,radius = root
        best = -float('inf')
        for step in range(MAX_FACE_REDUCTIONS + 1):
            diff = z[:,label]-z[:,rival]
            low = float((diff[0]-_rad(diff)).lo)
            if not math.isfinite(low):
                raise ArithmeticError('nonfinite face bound')
            stats['faces'].append([int((lo<hi).sum()),low])
            best = max(best,low)
            if best>VIT_GUARD or time.monotonic()+1.5>=deadline:
                return best,stats
            if step == MAX_FACE_REDUCTIONS:
                break
            left, right = vit_face_check.minimizing_face(self, tape, weights, lo, hi)
            if torch.equal(left,lo) and torch.equal(right,hi):
                break
            lo,hi = left,right
            z,tape,radius = self.forward(lo,hi)
        # The optimizer only chooses slopes and split indices. No optimizer
        # decision can close a branch of the checked tree.
        evidence = dict(levels=[])
        guesses = self.proposal(tape)
        _split(net,guesses,weights.mid,diff[0].mid,radius.mid,best,stats,deadline-1,evidence)
        if evidence['levels']:
            # The extension and the initial minimum consume the same checked
            # leaves. An extension on a different face always checks a new tree.
            value, detail = fallback(self, net, lo, hi, label, rival, evidence['levels'],
                                     tape, diff[0], radius, deadline - 1.)
            stats['tree_lower'] = detail['tree_lower']
            if detail['unresolved']:
                stats['extension'] = detail
            best = max(best, value)
        return best,stats


@torch.no_grad()
def check(net,lo,hi,label,rivals,deadline):
    stats = dict(replay="binary64-interval-v1", root=[], refined={}, certified=False)
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        stats["reason"] = "deadline"
        return lo.new_full((len(rivals),), -math.inf), stats
    replay = Replay(net)
    root = replay.forward(lo,hi)
    z = root[0]
    diff = z[:,label,None]-z[:,rivals]
    best = (diff[0]-_rad(diff)).lo
    stats["root"] = best.tolist()
    if not bool(torch.isfinite(best).all()):
        raise ArithmeticError('invalid root')
    for j in torch.nonzero(best<=VIT_GUARD).flatten().tolist():
        if time.monotonic()+1.5>=deadline:
            break
        if not net.params.tight:
            v,rec = replay.faces(net,lo,hi,label,rivals[j],root,deadline)
        else:
            v,rec = replay.short(net,lo,hi,label,rivals[j],root,deadline)
        if not math.isfinite(v):
            raise ArithmeticError("nonfinite refined margin")
        stats['refined'][str(rivals[j])] = rec
        best[j] = max(float(best[j]),v)
    stats['certified'] = (bool((torch.isfinite(best)&(best>VIT_GUARD)).all())
                          and time.monotonic()<deadline)
    return best,stats
