"""Interval proof replay for real-valued ViT margin bounds.

The search can suggest arbitrary slopes or split axes. No network evaluation
at a finite set of test points is involved in any of these proof rules.
"""
import time
import math
import torch
import torch.nn.functional as F
from .vit_interval import Ball, cat, fresh, _add, _aff, _attention, _rad, _relu, _shape
from .vit_surrogate import checked_leaves, fallback


class Replay:
    def __init__(self,net):
        self.k,self.depth = net.k,net.depth
        self.w = {k:Ball(v) for k,v in net.w.items()}
        self.mat = [Ball(m) for m in net.mat]
        self.eps = net.eps
        self.scales = {}

    def _scale(self,name):
        if name not in self.scales:
            self.scales[name] = self.w[name+'weight']/(self.w[name+'running_var']+self.eps).sqrt()
        return self.scales[name]

    def norm(self,x,name):
        scale = self._scale(name)
        bias = self.w[name+'bias']-scale*self.w[name+'running_mean']
        z = x*scale
        return cat((z[:1]+bias,z[1:]))

    def forward(self,lo,hi):
        w,k = self.w,self.k
        def patch(x):
            return F.unfold(x,k,stride=k).transpose(1,2)
        box = Ball.endpoints(patch(lo),patch(hi))
        radius = Ball(box.rad)
        weight = w['0.projection.weight'].flatten(1).T
        c = Ball(box.mid) @ weight + w['0.projection.bias']
        c = cat((w['0.cls_token'].reshape(1,1,48),c),1)+w['0.positions']
        n = (32//k)**2
        eye = torch.eye(n+1,device=lo.device,dtype=lo.dtype)[1:,None,:,None]
        g = (radius[0,:,:,None]*weight)[:,:,None,:]*eye
        x = cat((c,g.reshape(-1,n+1,48)))
        tape = []
        for i in range(self.depth):
            a,b = f'1.{i}.0.fn.',f'1.{i}.1.fn.'
            m = self.mat[6*i:6*i+6]
            h = self.norm(x,a+'0.norm.')
            q,k0,v = [_shape(_aff(h,m[j],w[a+'1.'+name+'.bias']))
                      for j,name in enumerate(('query','key','value'))]
            y,t = _attention(q,k0,v,k==16)
            del q,k0,v,h
            x = _add(x,_aff(y.transpose(1,2).reshape(len(y),-1,48),m[3],w[a+'1.out.bias']))
            del y
            z = _aff(self.norm(x,b+'0.norm.'),m[4],w[b+'1.0.bias'])
            t.update(fc=z[0],fr=Ball(_rad(z).hi))
            if k==16:
                t['fg'] = z[1:]
                if i==self.depth-1:
                    aw = (m[3] @ (self._scale(b+'0.norm.')[:,None]*m[4])).reshape(3,16,-1)
                    proj = (t['vnoise'] @ aw[:,None]).abs().sum(2)
                    ev = (t['rp'] @ proj).sum(0)
                    start = 1+len(t['qgen'])
                    # Only the probability generators occur between original
                    # columns and the last 3*5*16 product-error columns.
                    prob = z[start:start+75].abs().sum(0)
                    residual = (prob+ev).hi
                    t['fr'] = Ball((z[1:start].abs().sum(0)+residual).hi)
                    t['fg'] = cat((z[1:start],fresh(residual)))
            z = _relu(z)
            t['zc'] = z[0]
            tape.append(t)
            x = _add(x,_aff(z,m[5],w[b+'1.3.bias']))
            del z
        return _aff(self.norm(x.sum(1)/(n+1),'2.1.'),w['2.2.weight'].T,w['2.2.bias']),tape,radius

    def dual(self,tape,weights,center,radius,alpha,phases=None,omega=None):
        """Bound each signed margin on its whole face or selected ReLU region."""
        n = (32//self.k)**2+1
        a = (weights*self._scale('2.1.'))[:,None,:]*alpha.new_ones((len(alpha),n,1))/n
        value = center
        for i in reversed(range(self.depth)):
            t = tape[i]
            m = self.mat[6*i:6*i+6]
            b = a @ m[5].T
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
            a = a + ((coef @ m[4].T)*self._scale(f'1.{i}.1.fn.0.norm.'))
            d = _shape(a @ m[3].T)
            if self.k==16:
                value = value - (Ball(d.rad)*t['yr']).sum((1,2,3))
                d = Ball(d.mid)
            q,k,v,p = t['q'],t['k'],t['v'],t['p']
            dv = d @ v.transpose(-1,-2)
            dv = dv - (dv*p).sum(-1,True)
            av = p.transpose(-1,-2) @ d
            if self.k==16:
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
            ds = p*dv*.25
            h = []
            for z,w,key in zip((ds @ k,ds.transpose(-1,-2) @ q,av),m[:3],('rq','rk','rv')):
                if self.k==16:
                    value = value - (Ball(z.rad)*t[key]).sum((1,2,3))
                    z = Ball(z.mid)
                h.append(z.transpose(1,2).reshape(len(a),n,48) @ w.T)
            a = a + (h[0]+h[1]+h[2])*self._scale(f'1.{i}.0.fn.0.norm.')
        dx = a[:,1:] @ self.w['0.projection.weight'].flatten(1)
        return (value-(dx.abs()*radius).sum((1,2))).lo

    def check_tree(self,levels,tape,weights,center,radius):
        """Reconstruct every branch and ignore all claimed leaf bounds."""
        return checked_leaves(self, levels, tape, weights, center, radius)[2].min()

    def short(self,net,lo,hi,label,rival,root,deadline,level):
        from .vit_quad_check import quadratic
        z,tape,radius = root
        weights = self.w['2.2.weight'][label]-self.w['2.2.weight'][rival]
        center = z[0,label]-z[0,rival]
        records = {}
        guess = [dict({k:v.mid.clone() for k,v in t.items()},use=1.) for t in tape]
        alpha = torch.stack([((t['fc']+t['fr'])/(2*t['fr']).clamp_min(1e-30)).clamp(0,1)
                             for t in guess])[:,None]
        omegas = alpha.new_zeros((2,1,3,5,5))
        def check_slopes(slopes, omega):
            lb = self.dual(tape,weights[None],center,radius,slopes.transpose(0,1),
                           omega=omega.transpose(0,1))
            if lb.shape!=(1,) or not bool(torch.isfinite(lb).all()):
                raise ArithmeticError('invalid dual bound')
            return float(lb[0])
        best = check_slopes(alpha,omegas)
        records['projected'] = best
        if best<=1e-5 and time.monotonic()+1.<deadline:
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
        if best<=1e-5 and time.monotonic()+1.<deadline:
            records['quadratic'] = float(quadratic(self,tape,weights,center,radius[0]))
            best = max(best,records['quadratic'])
        if best<=1e-5 and time.monotonic()+2.<deadline:
            from .vit_quad_check import tighten_last
            tight, count = tighten_last(self,tape,weights,deadline-2.)
            records['tightened'] = count
            from .vit_quad_check import optimize_cut
            adaptive = optimize_cut(self,tight,weights,center,radius[0],deadline)
            records['adaptive'] = adaptive
            if adaptive:
                best = max(best,max(adaptive))
            if best<=1e-5 and time.monotonic()+1.5<deadline:
                value = float(quadratic(self,tight,weights,center,radius[0],.45,joint=True))
                records['joint'] = value
                best = max(best,value)
            if best<=1e-5 and time.monotonic()+2.<deadline:
                shifted = optimize_cut(self,tight,weights,center,radius[0],deadline,steps=16,recenter=True)
                records['recentered'] = shifted
                if shifted:
                    best = max(best,max(shifted))
        if best<=1e-5 and time.monotonic()+3.<deadline:
            from .vit_lift_check import refine
            value,proof = refine(self,net,lo,hi,label,rival,tape,deadline-1.)
            records['lifted'] = proof
            if value is not None:
                best = max(best,value)
        return best,records

    def faces(self,net,lo,hi,label,rival,root,deadline):
        from . import vit_face_check
        from .vit_faces import _split
        weights = (self.w['2.2.weight'][label]-self.w['2.2.weight'][rival])[None]
        stats = dict(faces=[],cases=[])
        z,tape,radius = root
        best = -float('inf')
        for step in range(13):
            diff = z[:,label]-z[:,rival]
            low = float((diff[0]-_rad(diff)).lo)
            if not math.isfinite(low):
                raise ArithmeticError('nonfinite face bound')
            stats['faces'].append([int((lo<hi).sum()),low])
            best = max(best,low)
            if best>1e-5 or time.monotonic()+1.5>=deadline:
                return best,stats
            if step==12:
                break
            c,r = vit_face_check.adjoint(self,tape,weights)
            l,u = (c-r).lo,(c+r).hi
            base,err = vit_face_check.plain(self,tape,weights)
            l,u = torch.maximum(l,(base-err).lo),torch.minimum(u,(base+err).hi)
            if not bool((torch.isfinite(l)&torch.isfinite(u)&(l<=u)).all()):
                raise ArithmeticError('invalid derivative intervals')
            def fold(v):
                return F.fold(v.transpose(1,2),(32,32),8,stride=8)
            left,right = torch.where(fold(u)<0,hi,lo),torch.where(fold(l)>0,lo,hi)
            if torch.equal(left,lo) and torch.equal(right,hi):
                break
            lo,hi = left,right
            z,tape,radius = self.forward(lo,hi)
        # The optimizer only chooses slopes and split indices. No optimizer
        # decision can close a branch of the checked tree.
        evidence = dict(levels=[])
        guesses = [dict({k:v.mid.clone() for k,v in t.items()},use=1.) for t in tape]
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
def check(net,lo,hi,label,rivals,deadline,level):
    replay = Replay(net)
    root = replay.forward(lo,hi)
    z,tape,rr = root
    diff = z[:,label,None]-z[:,rivals]
    best = (diff[0]-_rad(diff)).lo
    stats = dict(replay='binary64-interval-v1',root=best.tolist(),refined={},certified=False)
    if not bool(torch.isfinite(best).all()):
        raise ArithmeticError('invalid root')
    for j in torch.nonzero(best<=1e-5).flatten().tolist():
        if time.monotonic()+1.5>=deadline:
            break
        if net.k==8:
            v,rec = replay.faces(net,lo,hi,label,rivals[j],root,deadline)
        else:
            v,rec = replay.short(net,lo,hi,label,rivals[j],root,deadline,level)
        stats['refined'][str(rivals[j])] = rec
        best[j] = max(float(best[j]),v)
    stats['certified'] = (bool((torch.isfinite(best)&(best>1e-5)).all())
                          and time.monotonic()<deadline)
    return best,stats
