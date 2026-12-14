"""Whole-box bounds after extending selected ReLU cases to affine gates.

For a prefix P of a case tree let N_P replace a fixed inactive gate by zero
and a fixed active gate by the identity. Induction over layers proves N_P=N
at every input satisfying P. It follows that min_box N_P <= min_{box,P} N
for the margin objective. Derivative reduction may run over the full box of
N_P, even though it would be invalid to assume that the region P is a box.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .vit_face_check import adjoint, plain
from .vit_faces import _split
from .vit_interval import Ball, cat, where
from .vit_interval import _add, _aff, _attention, _rad, _relu, _shape


def _patch(replay, lo, hi):
    """Omit generators only for exactly fixed input components."""
    def unfold(x):
        return F.unfold(x, 8, stride=8).transpose(1, 2)
    box = Ball.endpoints(unfold(lo), unfold(hi))
    rr = Ball(box.rad)
    w = replay.w
    weight = w['0.projection.weight'].flatten(1).T
    c = Ball(box.mid) @ weight + w['0.projection.bias']
    c = cat((w['0.cls_token'].reshape(1, 1, 48), c), 1) + w['0.positions']
    token, variable = torch.nonzero(box.rad[0], as_tuple=True)
    values = rr[0, token, variable, None] * weight[variable]
    i = torch.arange(len(token), device=token.device)
    mid = box.mid.new_zeros(len(token), 17, 48)
    rad = torch.zeros_like(mid)
    mid[i, 1+token] = values.mid
    rad[i, 1+token] = values.rad
    return cat((c, Ball(mid, rad))), rr


def _gates(z, fixed, t):
    """Apply each affine gate globally, including outside the original case."""
    # Use a stable negative dummy at assigned positions. An exact zero can
    # acquire a tiny radius during outward rounding, creating extra symbols.
    mask = fixed >= 0
    unassigned = cat((where(mask, -1., z[:1]), where(mask, 0., z[1:])))
    y = _relu(unassigned)
    y = cat((where(mask, where(fixed == 1, z, 0.), y[:len(z)]), y[len(z):]))
    # The reverse pass works entirely in deviations from propagated centers.
    # For an affine gate its deviation is either identically 0 or exactly
    # the preactivation deviation, with no offset. Encode those two maps by
    # the local coordinates (-1,0) and (1,1) for (fc,zc), with radius zero.
    # These are derivative/offset records only, never forward bounds on z.
    t.update(fc=where(mask, 2*fixed.double()-1., z[0]),
             fr=where(mask, 0., Ball(_rad(z).hi)),
             zc=where(mask, fixed.double(), y[0]))
    return y


def _forward(replay, lo, hi, phase):
    w = replay.w
    x, radius = _patch(replay, lo, hi)
    tape = []
    for i in range(3):
        a, b = f'1.{i}.0.fn.', f'1.{i}.1.fn.'
        m = replay.mat[6*i:6*i+6]
        h = replay.norm(x, a+'0.norm.')
        q, k, v = [_shape(_aff(h, m[j], w[a+'1.'+name+'.bias']))
                   for j, name in enumerate(('query', 'key', 'value'))]
        y, t = _attention(q, k, v, False)
        del q, k, v, h
        x = _add(x, _aff(y.transpose(1, 2).reshape(len(y), -1, 48), m[3], w[a+'1.out.bias']))
        del y
        z = _aff(replay.norm(x, b+'0.norm.'), m[4], w[b+'1.0.bias'])
        z = _gates(z, phase[i], t)
        tape.append(t)
        x = _add(x, _aff(z, m[5], w[b+'1.3.bias']))
        del z
    return _aff(replay.norm(x.sum(1)/17, '2.1.'), w['2.2.weight'].T, w['2.2.bias']), tape, radius


def _case(replay, net, lo, hi, label, rival, weights, phase, deadline, depth):
    stats = dict(faces=[], cases=[])
    best = -math.inf
    for step in range(10):
        if time.monotonic()+.65 >= deadline:
            return best, stats
        z, tape, radius = _forward(replay, lo, hi, phase)
        diff = z[:, label] - z[:, rival]
        bound = float((diff[0] - _rad(diff)).lo)
        if not math.isfinite(bound):
            raise ArithmeticError('nonfinite affine-gate margin')
        best = max(best, bound)
        stats['faces'].append([int((lo < hi).sum()), bound])
        if best > 1e-5:
            return best, stats
        if step == 9 or time.monotonic()+1. >= deadline:
            break
        c, r = adjoint(replay, tape, weights)
        b, e = plain(replay, tape, weights)
        low = torch.maximum((c-r).lo, (b-e).lo)
        high = torch.minimum((c+r).hi, (b+e).hi)
        if not bool((torch.isfinite(low) & torch.isfinite(high) & (low <= high)).all()):
            raise ArithmeticError('invalid affine-gate derivative')
        def fold(x):
            return F.fold(x.transpose(1, 2), (32, 32), 8, stride=8)
        left = torch.where(fold(high) < 0, hi, lo)
        right = torch.where(fold(low) > 0, lo, hi)
        if torch.equal(left, lo) and torch.equal(right, hi):
            break
        lo, hi = left, right
    evidence = dict(levels=[])
    guess = [dict({k: v.mid.clone() for k, v in t.items()}, use=1.) for t in tape]
    _split(net, guess, weights.mid, diff[0].mid, radius.mid, best, stats, deadline-.6, evidence)
    if evidence['levels']:
        if depth < 4 and time.monotonic()+1.5 < deadline:
            lower, extension = _extend(replay, net, lo, hi, label, rival,
                                       evidence['levels'], tape, diff[0], radius,
                                       deadline, phase, depth)
            stats['extension'] = extension
        else:
            lower = float(replay.check_tree(evidence['levels'], tape, weights, diff[0], radius))
        if not math.isfinite(lower):
            raise ArithmeticError('nonfinite affine-gate subtree')
        stats['tree_lower'] = lower
        best = max(best, lower)
    return best, stats


def _cover(levels):
    """Derive all leaves and prefixes from split choices; ignore claimed phases."""
    paths = {1: torch.full((3, 17, 96), -1, dtype=torch.int8, device='cpu')}
    active = {1}
    leaves = []
    for level in levels:
        n = len(active)
        if (not n or level['ids'].shape != (n,) or level['split'].shape != (n,)
                or level['ids'].dtype != torch.long or level['split'].dtype != torch.long
                or level['alpha'].shape != (n,3,17,96) or level['alpha'].dtype != torch.float64):
            raise ValueError('invalid affine extension dimensions')
        ids = level['ids'].tolist()
        if len(ids) != len(active) or set(ids) != active:
            raise ValueError('incomplete ReLU frontier')
        active = set()
        for j, (node, index) in enumerate(zip(ids, level['split'].tolist(), strict=True)):
            phase = paths[node]
            if index == -1:
                leaves.append((node, level['alpha'][j]))
            elif 0 <= index < phase.numel() and phase.flatten()[index] == -1:
                for side in (0, 1):
                    child = phase.clone()
                    child.flatten()[index] = side
                    paths[2*node+side] = child
                    active.add(2*node+side)
            else:
                raise ValueError('invalid ReLU split')
    if active or not leaves:
        raise ValueError('missing ReLU leaves')
    return paths, leaves


@torch.no_grad()
def checked_leaves(replay, levels, tape, weights, center, radius, fixed=None):
    """Rebuild exhaustive phases and recompute all leaf bounds on this face."""
    paths, leaves = _cover(levels)
    alpha = torch.stack([a for _, a in leaves])
    if not bool(torch.isfinite(alpha).all()):
        raise ValueError('nonfinite slopes')
    phases = torch.stack([paths[n] for n, _ in leaves]).to(alpha.device)
    if fixed is not None and bool(((phases >= 0) & (fixed >= 0)).any()):
        raise ValueError('case tree reassigns an inherited affine gate')
    bounds = torch.cat([replay.dual(tape, weights, center, radius, a, p)
                        for a, p in zip(alpha.split(64), phases.split(64), strict=True)])
    if bounds.shape != (len(leaves),) or not bool(torch.isfinite(bounds).all()):
        raise ArithmeticError('nonfinite leaf bounds')
    return paths, [node for node, _ in leaves], bounds


@torch.no_grad()
def fallback(replay, net, lo, hi, label, rival, levels, tape, center, radius, deadline):
    """Replay one complete tree, then tighten open subtrees by affine extension."""
    if replay.k != 8 or replay.depth != 3:
        raise ValueError('expected a patch-8 network')
    fixed = torch.full((3, 17, 96), -1, device=lo.device, dtype=torch.int8)
    return _extend(replay, net, lo, hi, label, rival, levels, tape, center, radius,
                   deadline, fixed, 0)


def _extend(replay, net, lo, hi, label, rival, levels, tape, center, radius,
            deadline, fixed, nesting):
    # A child is a partition of the current affine-extension network on
    # its reduced face. This face can omit original inputs, since it still
    # contains a minimizer of the entire current extension. Every sibling
    # contributes to its parent's minimum even if the deadline interrupts.
    weights = (replay.w['2.2.weight'][label]-replay.w['2.2.weight'][rival])[None]
    paths, nodes, bounds = checked_leaves(replay, levels, tape, weights, center, radius, fixed)
    values = bounds.tolist()
    unresolved = [j for j, val in enumerate(values) if val <= 1e-5]
    stats = dict(tree_lower=min(values), leaves=len(values), unresolved=len(unresolved), groups=[])
    if not unresolved or len(levels) == 1:
        return min(values), stats
    # An extension for a shared ancestor also covers every descendant.
    # Prefer deeper prefixes when the number of open groups is small.
    cap = 12 if nesting == 0 else (4 if nesting == 1 else 3)
    for depth in range(min(17, len(levels)-1), 0, -1):
        groups = {}
        for j in unresolved:
            node = nodes[j]
            prefix = node >> max(0, node.bit_length()-1-depth)
            groups.setdefault(prefix, []).append(j)
        if len(groups) <= cap:
            break
    stats['prefix_depth'] = depth
    for prefix, members in sorted(groups.items(), key=lambda item: -min(values[j] for j in item[1])):
        if time.monotonic()+1.0 >= deadline:
            break
        child = torch.maximum(fixed, paths[prefix].to(lo.device))
        lower, detail = _case(replay, net, lo, hi, label, rival, weights,
                              child, deadline, nesting+1)
        stats['groups'].append(dict(prefix=prefix, count=len(members), **detail))
        for j in members:
            values[j] = max(values[j], lower)
        if lower <= 1e-5:
            break
    stats['unresolved_after'] = sum(x <= 1e-5 for x in values)
    return min(values), stats
