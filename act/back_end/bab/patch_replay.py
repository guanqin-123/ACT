"""Independent sparse CROWN bounds for spatial conjunctions of unsafe rows.

A query on one cell only needs the receptive field of that cell. A local
transpose convolution expands a square patch, a residual join centers its
two patches, and a nonoverlapping pool doubles each spatial extent. Clip
the coefficients at the true image boundary after each expansion. All
unselected coordinates keep their independent interval enclosure.
"""
import logging
from math import prod
from time import monotonic

import torch
import torch.nn.functional as F

from act.back_end.bab.phase_cover import cover_phases
from act.back_end.bab.root_replay import PhaseBatch, ReplayedRoot, double_model
from act.back_end.replay_arithmetic import _allowance, _conv_rows, _lower_trial, _outward, residual_upper
from act.back_end.core import Bounds, get_topo_order
from act.back_end.layer_schema import LayerKind as K
from act.back_end.solver.solver_dual import certification_tolerance
from act.front_end.specs import OutKind

log = logging.getLogger(__name__)


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _budget(deadline):
    if monotonic() >= deadline:
        raise TimeoutError("spatial replay deadline")


def _join(a, b):
    if a.size(-1) < b.size(-1):
        a, b = b, a
    gap = a.size(-1) - b.size(-1)
    _check(gap % 2 == 0 and a.shape[:2] == b.shape[:2], "misaligned residual patches")
    return a + F.pad(b, (gap // 2,) * 4)


@torch.no_grad()
def _maximize(trial, slopes, deadline, rates, phases=None):
    """Optimize a feasible relaxation and retain the best certified row values."""
    best = None
    for rate in (*rates, 0.):
        _budget(deadline)
        # Patch slopes are allocated on the first visit to each local ReLU.
        with torch.set_grad_enabled(bool(rate)):
            value = trial(not rate)
            best = value.detach() if best is None else torch.maximum(best, value.detach())
            if not rate or not value.requires_grad:
                break
            params = list(slopes.values())
            if phases is not None:
                params.extend(phases.prices.values())
            gradients = torch.autograd.grad(value.sum(), params, allow_unused=True)
        for slope, gradient in zip(params, gradients, strict=True):
            if gradient is not None:
                slope.add_(gradient.sign(), alpha=rate).clamp_(0., 1.)
    return best


class _PhaseHints:
    """Store only feasible starting prices for open parents of one objective.

    Certificates, signs and pruning decisions never come from this cache.
    Each child reconstructs its own complete PhaseBatch and replays support.
    """
    def __init__(self, residuals):
        self.ids = {lid: torch.where(v > 0)[0] for lid, v in residuals.items()}
        self.parents = {}
        self.last = None

    @torch.no_grad()
    def capture(self, slopes, prices):
        def pack(state):
            return torch.cat([state[k].index_select(1, ids) for k, ids in self.ids.items()], 1)
        self.last = torch.stack((pack(slopes), pack(prices)), 1)

    def remember(self, path, lane):
        self.parents[path] = self.last[lane]

    @torch.no_grad()
    def restore(self, paths, slopes, prices):
        if not paths[0]:
            return
        # The two children are queued consecutively. An odd final batch is
        # possible only at the node cap, where a partial cover is discarded.
        parents = [path[:-1] for path in paths]
        packed = torch.stack([self.parents[path] for path in parents])
        for path in set(parents):
            del self.parents[path]
        packed.nan_to_num_(nan=0., posinf=1., neginf=0.).clamp_(0., 1.)
        start = 0
        for lid, ids in self.ids.items():
            end = start + len(ids)
            slopes[lid].index_copy_(1, ids, packed[:, 0, start:end])
            prices[lid].index_copy_(1, ids, packed[:, 1, start:end])
            start = end


class PatchRoot(ReplayedRoot):
    """Symmetric odd convolutions and 2x2 nonoverlapping average pooling."""
    pooled = True

    def __init__(self, source, bounds, deadline):
        net = double_model(source)
        order = get_topo_order(net)
        seed, last, assertion = order[1], order[-2], order[-1]
        _check(net.preds[order[0]] == [] and net.preds[seed] == [order[0]]
               and net.by_id[assertion].kind == K.ASSERT and net.preds[assertion] == [last]
               and net.by_id[last].kind == K.FLATTEN, "unexpected model endpoints")
        shape = net.by_id[seed].params["lb"].shape
        _check(len(shape) == 4 and shape[0] == 1 and
               prod(shape) == len(net.by_id[seed].out_vars) == len(net.by_id[order[0]].out_vars),
               "expected a single channel-first image")
        self.shapes = {seed: shape[1:]}
        for lid in order[2:-1]:
            layer = net.by_id[lid]
            preds, p = net.preds[lid], layer.params
            _check(len(preds) == (2 if layer.kind == K.ADD else 1), "unexpected arity")
            shape = self.shapes[preds[0]]
            if layer.kind == K.CONV2D:
                k = p["weight"].shape[-1]
                _check(k in (1, 3) and tuple(p["weight"].shape[1:]) == (shape[0], k, k)
                       and tuple(p["stride"]) == (1, 1) and tuple(p["padding"]) == (k // 2,) * 2
                       and tuple(p["dilation"]) == (1, 1) and p.get("groups", 1) == 1
                       and tuple(p["input_shape"]) == (1, *shape), "unsupported convolution")
                shape = (p["weight"].size(0), *shape[1:])
            elif layer.kind == K.AVGPOOL2D:
                _check(tuple(p["input_shape"]) == (1, *shape), "unexpected pool input")
                shape = (shape[0], shape[1] // 2, shape[2] // 2)
            elif layer.kind == K.ADD:
                _check(self.shapes[preds[1]] == shape and p.get("bias") is None,
                       "unexpected residual geometry")
            elif layer.kind == K.FLATTEN:
                _check(lid == last and p["start_dim"] == 1 and p["end_dim"] in (-1, 3),
                       "expected a final flatten")
            elif layer.kind != K.RELU:
                raise ValueError(f"unexpected spatial layer {layer.kind}")
            _check(len(layer.out_vars) == prod(shape), "inconsistent spatial width")
            self.shapes[lid] = shape

        spec = net.by_id[assertion].params
        self.rows, self.thresholds = spec["C"], spec["thresholds"]
        _check(spec["kind"] == OutKind.UNSAFE_LINEAR and self.rows.ndim == 2
               and self.rows.size(1) == prod(self.shapes[last]) and 0 < len(self.rows) <= 32
               and self.thresholds.shape == (1, len(self.rows))
               and torch.equal(self.rows.unsqueeze(0), spec["c"])
               and torch.equal(self.thresholds, spec["d"])
               and bool(self.rows.isfinite().all() & self.thresholds.isfinite().all()),
               "expected original conjunctive unsafe inequalities")
        self.needed = {last: self.rows.view(-1, *self.shapes[last][-2:]).ne(0.).any(0)}
        for lid in reversed(order[2:-1]):
            layer = net.by_id[lid]
            mask = self.needed[lid]
            if layer.kind == K.CONV2D and layer.params["weight"].size(-1) == 3:
                mask = F.max_pool2d(mask.float()[None], 3, stride=1, padding=1)[0].bool()
            if layer.kind == K.AVGPOOL2D:
                mask = mask.repeat_interleave(2, 0).repeat_interleave(2, 1)
            for pred in net.preds[lid]:
                self.needed[pred] = self.needed[pred] | mask if pred in self.needed else mask
        self.refined = 0
        super().__init__(source, net, {order[0]: bounds, seed: bounds}, deadline)
        _check(bool(torch.stack([(b.lb.isfinite() & b.ub.isfinite() & (b.lb <= b.ub)).all()
                                 for b in self.boxes.values()]).all()), "nonfinite patch enclosure")

    def _patch_batch(self, parent):
        return min(256, self.chunk)

    def _refine(self, parent, box, deadline):
        lower, upper = (x.view(self.shapes[parent]).clone() for x in (box.lb, box.ub))
        ids = ((lower < 0) & (upper > 0) & self.needed[parent]).nonzero()
        self.refined += len(ids)
        scales = {lid: v.amax() for lid, v in self._scales.items()}
        batch = self._patch_batch(parent) if lower.is_cuda else min(256, self.chunk)
        for part in ids.split(batch):
            if not len(part):
                break
            _budget(deadline)
            c, y, x = part.T
            safe = self._patch(parent, c, y, x, scales)
            lower[c, y, x] = torch.maximum(lower[c, y, x], safe.lb)
            upper[c, y, x] = torch.minimum(upper[c, y, x], safe.ub)
        return Bounds(lower.reshape_as(box.lb), upper.reshape_as(box.ub))

    def _patch(self, parent, channel, row, col, scales, *, alpha=None):
        n = len(row)
        channels, height, width = self.shapes[parent]
        seed = self.order[1]
        x = self.boxes[seed]
        base = x.lb.new_zeros(n, channels, 1, 1)
        base.scatter_(1, channel[:, None, None, None], 1.)
        if alpha is not None:
            # Paired objectives return lower bounds on z and -z. Their
            # positive-coefficient relaxations are optimized independently.
            base[n//2:].neg_()
        pending = {parent: base}
        lo, hi, error = (base.new_zeros(n) for _ in range(3))
        for lid in reversed(self.order[1:self.order.index(parent)+1]):
            a = pending.pop(lid, None)
            if a is None:
                continue
            layer = self.net.by_id[lid]
            _, h, w = self.shapes[lid]
            t, stride = a.size(-1), h // height
            # A nonoverlapping pool expands a cell to a block of stride
            # pixels. An odd padded strided filter centers it at one pixel.
            span = stride if self.pooled else 1
            _check(stride * height == h and stride * width == w and t >= span
                   and (t - span) % 2 == 0, "misaligned spatial expansion")
            offset = torch.arange(t, device=a.device) - (t - span) // 2
            r = row[:, None, None] * stride + offset[None, :, None]
            c = col[:, None, None] * stride + offset[None, None, :]
            valid = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            a = a * valid[:, None]
            if lid == seed or layer.kind == K.RELU:
                index = (r * w + c).clamp(0, h * w - 1)
                def gather(v):
                    return v.reshape(-1, h * w).T[index].permute(0, 3, 1, 2)
            if lid == seed:
                _check(not pending, "unconsumed spatial routes")
                l, u = gather(x.lb), gather(x.ub)
                pos, neg = a.clamp_min(0), a.clamp_max(0)
                lo += (pos*l + neg*u).sum((1, 2, 3))
                scale = (a.abs() * torch.maximum(l.abs(), u.abs())).sum((1, 2, 3))
                error += _allowance(scale, a[0].numel() + len(self.order))
                if alpha is not None:
                    return _lower_trial(lo, error)
                hi += (pos*u + neg*l).sum((1, 2, 3))
                return _outward(lo, hi, error)
            # Use the largest coordinate allowance of this layer. This
            # dominates the full unsigned dot product, including at edges.
            error += a.abs().sum((1, 2, 3)) * scales[lid] + self._floors[lid]
            if layer.kind == K.CONV2D:
                p = layer.params
                if p.get("bias") is not None:
                    bias = a.sum((2, 3)) @ p["bias"].flatten()
                    lo += bias
                    if alpha is None:
                        hi += bias
                if lid == parent:
                    # The seed has just one nonzero output coordinate. Read
                    # its filter instead of multiplying all channels by zero.
                    out = p["weight"].index_select(0, channel)
                    if alpha is not None:
                        out[n//2:].neg_()
                else:
                    out = self._conv_adjoint(layer, a)
            elif layer.kind == K.AVGPOOL2D:
                out = a.repeat_interleave(2, 2).repeat_interleave(2, 3) * .25
            elif layer.kind == K.RELU:
                rho = gather(self._residuals[lid])
                lo += (a.clamp_max(0) * rho).sum((1, 2, 3))
                slope = gather(self._slopes[lid])
                if alpha is None:
                    hi += (a.relu() * rho).sum((1, 2, 3))
                else:
                    if lid not in alpha:
                        alpha[lid] = slope.detach().clone().requires_grad_(True)
                    # Stable units have zero residual. A positive residual
                    # occurs only at an unstable unit in this root enclosure.
                    slope = torch.where((a >= 0) & (rho > 0), alpha[lid], slope)
                out = a * slope
            else:
                out = a
            for pred in self.net.preds[lid]:
                pending[pred] = _join(pending[pred], out) if pred in pending else out
        raise ValueError("spatial replay missed input")

    def _optimize(self, parent, rows, deadline, rates, *, paths=None, hints=None):
        slopes = {lid: self._slopes[lid].expand(len(rows), -1).clone()
                  for lid in self.order[:self.order.index(parent)] if lid in self._slopes}
        if not slopes:
            return self._support(parent, rows).lb
        phases = PhaseBatch(slopes, paths) if paths is not None else None
        if hints is not None:
            hints.restore(paths, slopes, phases.prices)
        for slope in slopes.values():
            slope.requires_grad_(True)
        if phases is not None:
            for price in phases.prices.values():
                price.requires_grad_(True)

        def trial(rank):
            return self._support(parent, rows, slopes, phases=phases, rank=rank)

        best = _maximize(trial, slopes, deadline, rates, phases)
        if hints is not None:
            hints.capture(slopes, phases.prices)
        return best if phases is None else (best, phases.choices())

    def _cell_bounds(self, parent, slots, deadline, rates):
        """Price both signs only on the selected cells' receptive fields."""
        shape = self.shapes[parent]
        coords = torch.unravel_index(slots.repeat(2), shape)
        scales = {lid: v.amax() for lid, v in self._scales.items()}
        slopes = {}

        def trial(_rank):
            return self._patch(parent, *coords, scales, alpha=slopes)

        return _maximize(trial, slopes, deadline, rates)

    def _phase_cover(self, output, row, threshold, band, deadline, *, max_nodes=512, inherit=False):
        """Prove one entire objective by exhaustive binary phase splitting.

        Each child keeps its complete decision path. An unresolved row
        without another useful split or an unfinished frontier is unknown.
        """
        _budget(deadline)
        if not self._slopes or row.shape[0] != 1:
            return None, 0
        rates = tuple(.22 * .83**step for step in range(24))
        hints = _PhaseHints(self._residuals) if inherit else None
        child_rates = (.12, .09, .065, .045, .03, .02, .012, .006)

        def evaluate(paths):
            rows = row.expand(len(paths), -1)
            if hints is None:
                return self._optimize(output, rows, deadline, rates, paths=paths)
            trial_rates = child_rates if paths[0] else rates
            return self._optimize(output, rows, deadline, trial_rates, paths=paths, hints=hints)

        return cover_phases(evaluate, threshold, band, deadline, max_nodes=max_nodes,
                            on_split=hints.remember if hints is not None else None)

    def _tighten(self, output, row, deadline, *, limit=64, layers=1):
        # Cover the most expensive residuals across all open objectives.
        # Rank once so rivals sharing a classifier do not pay for the
        # same hidden neurons repeatedly.
        tightened = 0
        pending = {output: row}
        selected = []
        for lid in reversed(self.order[2:-1]):
            a = pending.pop(lid, None)
            if a is None:
                continue
            layer, preds = self.net.by_id[lid], self.net.preds[lid]
            if layer.kind != K.RELU:
                routes, _ = self.affine_backward(layer, a, preds)
                for pred, route in zip(preds, routes, strict=True):
                    pending[pred] = pending[pred] + route if pred in pending else route
                continue
            if self.net.preds[preds[0]] == [self.order[1]]:
                # The first affine image already has exact box support.
                continue
            # In a multi-layer pass both positive and negative coefficients
            # can lose slack when prices change after an earlier refinement.
            magnitude = a.abs() if layers > 1 else (-a).relu()
            cost = magnitude.amax(0) * self._residuals[lid]
            ids = torch.where(cost > 0)[0]
            ids = ids[cost[ids].argsort(descending=True)[:limit]]
            selected.append((lid, preds[0], ids))
            s = self._slopes[lid]
            layers -= 1
            if layers == 0:
                break
            # This is an ordering heuristic only. The next layer's actual
            # enclosure comes from an independent reverse propagation.
            route = a * s
            pred = preds[0]
            pending[pred] = pending[pred] + route if pred in pending else route
        # Refine from inputs to outputs so later layers can use the
        # improved enclosures of their predecessors.
        for lid, parent, ids in reversed(selected):
            rates = (.2, .1) if limit <= 64 else (.22, .16, .10, .075, .05, .025, .015)
            b = self.boxes[lid]
            lo, hi = b.lb.clone(), b.ub.clone()
            local = parent in self.shapes
            if not local and len(ids) <= 128 and deadline - monotonic() > 45.:
                # Dense classifier cells combine all spatial locations.
                # Retain the first trials, then give each sign enough
                # projected movement to reach either slope endpoint.
                rates += tuple(.13 * .88**k for k in range(20))
            for part in ids.split(32 if local else 8):
                if not len(part):
                    break
                if local:
                    trial = self._cell_bounds(parent, part, deadline, rates)
                else:
                    seeds = lo.new_zeros(len(part), lo.numel())
                    seeds.scatter_(1, part[:, None], 1.)
                    trial = self._optimize(parent, torch.cat((seeds, -seeds)), deadline, rates)
                lower, upper = trial.chunk(2)
                lo[0, part] = torch.maximum(lo[0, part], lower)
                hi[0, part] = torch.minimum(hi[0, part], -upper)
            _check(bool((lo.isfinite() & hi.isfinite() & (lo <= hi)).all()), "invalid tightened interval")
            self.boxes[lid] = Bounds(lo, hi)
            crossing = (lo < 0) & (hi > 0)
            s = torch.where(crossing, hi / (hi - lo), (lo >= 0).double())
            self._slopes[lid] = s
            self._residuals[lid] = torch.where(crossing, residual_upper(lo, hi, s), 0.).flatten()
            tightened += len(ids)
        return tightened

    def screen(self, deadline):
        """One strictly excluded inequality excludes the unsafe conjunction."""
        output = self.order[-2]
        initial = self._support(output, self.rows).lb
        band = certification_tolerance(self.thresholds[0].to(self.source.by_id[self.order[-1]].params["C"]))
        row = int((initial - self.thresholds[0]).argmax())
        objective = self.rows[row:row+1]
        count = 0
        lower = initial[row]
        if lower <= self.thresholds[0, row] + band[row]:
            count = self._tighten(output, objective, deadline)
            trial = self._optimize(output, objective, deadline, (.2, .15, .1, .05))
            lower = torch.maximum(lower, trial[0])
        margin = lower - self.thresholds[0, row]
        info = dict(row=row, margin=float(margin), patch_rows=self.refined, tightened=count,
                    initial_slack=(initial-self.thresholds[0]).tolist())
        if margin.isfinite() and margin > band[row]:
            _budget(deadline)
            return True, info

        # A nonnegative combination of simultaneous upper bounds is also an
        # upper bound. Restrict to unit coefficients and identical thresholds
        # so the synthesized dyadic rows and targets are exact in binary64.
        if (1 < len(self.rows) <= 8 and (self.thresholds == self.thresholds[0, 0]).all()
                and ((self.rows == 0) | (self.rows.abs() == 1)).all()):
            i, j = torch.triu_indices(len(self.rows), len(self.rows), 1, device=self.rows.device)
            mix = torch.arange(1, 8, dtype=self.rows.dtype, device=self.rows.device) / 8
            a = mix.repeat_interleave(len(i))[:, None]
            i, j = i.repeat(7), j.repeat(7)
            pairs = self.rows[i] * a + self.rows[j] * (1 - a)
            objectives = torch.cat((self.rows, pairs))
            for stage in range(2):
                values = torch.cat([self._optimize(output, part, deadline,
                                    (.2, .15, .1, .05, .035, .02, .01))
                                    for part in objectives.split(16)])
                index = int(values.argmax())
                margin = values[index] - self.thresholds[0, 0]
                info["joint_margin"] = float(margin)
                if index >= len(self.rows):
                    k = index - len(self.rows)
                    info["joint_rows"] = [int(i[k]), int(j[k]), float(a[k, 0])]
                else:
                    info["joint_rows"] = [index]
                _budget(deadline)
                if margin.isfinite() and margin > band.max():
                    return True, info
                if stage == 0:
                    extra = self._tighten(output, objectives[index:index+1], deadline, limit=560, layers=7)
                    info["tightened"] += extra
            # Spend the remaining optimization on a small number of joint
            # objectives. The projections keep all slopes in [0, 1].
            best = objectives.index_select(0, values.topk(min(len(values), 12)).indices)
            rates = tuple(.15 * .96**k for k in range(112))
            bound, winner = self._optimize(output, best, deadline, rates).max(0)
            margin = bound - self.thresholds[0, 0]
            info["refined_margin"] = float(margin)
            _budget(deadline)
            if margin.isfinite() and margin > band.max():
                return True, info
            # The scale of a linear output is arbitrary. A fixed cutoff on
            # its negative margin can skip every viable phase split. Use
            # the best refined inequality, then cover all its descendants.
            if margin.isfinite() and deadline - monotonic() > 3:
                objective = best.index_select(0, winner.reshape(1))
                certified, count = self._phase_cover(
                    output, objective, self.thresholds[0, 0], band.max(), deadline,
                    max_nodes=8192, inherit=True,
                )
                info["phase_boxes"] = count
                if certified is not None:
                    info["certified_margin"] = float(certified - self.thresholds[0, 0])
                return certified is not None, info
        _budget(deadline)
        return False, info


@torch.no_grad()
def screen_spatial(net, bounds, deadline):
    """No relaxed endpoints or dual state enter this independent check."""
    return PatchRoot(net, bounds, deadline).screen(deadline)


class StridedRoot(PatchRoot):
    """Sequential, symmetrically padded convolutions before a dense head."""
    pooled = False

    def __init__(self, source, bounds, deadline):
        net = double_model(source)
        order = get_topo_order(net)
        _check(not net.preds[order[0]] and all(net.preds[b] == [a] for a, b in zip(order, order[1:])),
               "expected a single sequential network")
        shape = tuple(bounds.lb.shape[1:])
        _check(len(shape) == 3 and prod(shape) == len(net.by_id[order[0]].out_vars)
               == len(net.by_id[order[1]].out_vars), "expected a channel-first image")
        self.shapes = {order[1]: shape}
        self.needed = {}
        self._live_filters = {}
        self.refined = 0
        dense = False
        for lid in order[2:-1]:
            layer = net.by_id[lid]
            p = layer.params
            if dense:
                _check(layer.kind in (K.DENSE, K.SCALE, K.BIAS, K.RELU), "unexpected classifier")
                continue
            if layer.kind == K.FLATTEN:
                _check(p["start_dim"] == 1 and p["end_dim"] in (-1, 3)
                       and len(layer.out_vars) == prod(shape), "unexpected flatten")
                dense = True
                continue
            if layer.kind == K.CONV2D:
                k, stride = p["weight"].size(-1), p["stride"][0]
                _check(k in (1, 3) and tuple(p["weight"].shape[1:]) == (shape[0], k, k)
                       and stride in (1, 2) and tuple(p["stride"]) == (stride, stride)
                       and tuple(p["dilation"]) == (1, 1) and p.get("groups", 1) == 1
                       and tuple(p["padding"]) == (k//2, k//2) and not any(d % stride for d in shape[1:])
                       and tuple(p["input_shape"]) == (1, *shape), "unsupported strided convolution")
                shape = (p["weight"].size(0), shape[1] // stride, shape[2] // stride)
            else:
                _check(layer.kind == K.RELU, "unexpected spatial layer")
            _check(len(layer.out_vars) == prod(shape), "invalid feature map width")
            self.shapes[lid] = shape
            self.needed[lid] = torch.ones(shape[1:], device=bounds.lb.device, dtype=torch.bool)
        _check(dense and net.by_id[order[-1]].kind == K.ASSERT, "expected a dense head")
        ReplayedRoot.__init__(self, source, net, {order[0]: bounds, order[1]: bounds}, deadline)

    def _patch_batch(self, parent):
        """Budget each temporary route from its actual receptive field."""
        span = 1
        peak = self.shapes[parent][0]
        for lid in reversed(self.order[2:self.order.index(parent)+1]):
            layer = self.net.by_id[lid]
            if layer.kind == K.CONV2D:
                p = layer.params
                span = (span - 1) * p["stride"][0] + p["weight"].size(-1)
                peak = max(peak, p["weight"].size(1) * span * span)
        # Keep each expanded route below 64 MiB except for a single
        # oversized row. The transient fold columns have their own cap.
        return max(1, min(1024, (8 << 20) // peak))

    def _conv_adjoint(self, layer, a, padding=(0, 0), size=None):
        """Skip only identically zero ReLU images in this unconditional root.

        A ReLU box stores preactivation endpoints. If every upper endpoint
        in a channel is nonpositive, every contribution from that channel
        vanishes. Restore the original layout before the next backward step.
        The full, uncompressed scale still pays the rounding allowance.
        """
        p = layer.params
        weight = p["weight"]
        channels = weight.size(1)
        if layer.id not in self._live_filters:
            pred, = self.net.preds[layer.id]
            entry = None
            if self.net.by_id[pred].kind == K.RELU:
                upper = self.boxes[pred].ub.reshape(channels, -1)
                live = torch.where(~(upper <= 0.).all(1))[0]
                # Smaller reductions rarely cover the cost of the scatter.
                if 0 < len(live) <= channels * .75:
                    entry = (live, weight.index_select(1, live))
            self._live_filters[layer.id] = entry
        entry = self._live_filters[layer.id]
        if entry is None:
            return super()._conv_adjoint(layer, a, padding, size)
        live, reduced = entry
        dense = _conv_rows(a, reduced, tuple(p["stride"]), padding, size)
        route = a.new_zeros(len(a), channels, *dense.shape[-2:])
        return route.index_copy_(1, live, dense)

    def _refine(self, parent, box, deadline):
        if parent in self.shapes:
            return super()._refine(parent, box, deadline)
        return ReplayedRoot._refine(self, parent, box, deadline)


@torch.no_grad()
def strided_lower_bounds(net, bounds, query, deadline):
    """Re-enclose each unstable convolutional coordinate and all TOP1 rows."""
    from act.back_end.bab.affine_basis import _valid_root

    root = StridedRoot(net, bounds, deadline)
    _check(_valid_root(root.net, root.order, root.boxes, query.c_rows[0].double(), {}),
           "invalid root after patch refinement")
    lower = root.lower_bounds(query, deadline)
    ids = torch.where(lower <= certification_tolerance(lower.to(query.c_rows)).double())[0]
    output = root.order[-2]
    batch = 16
    for part in ids.split(batch):
        if len(part):
            rows = query.c_rows.index_select(0, part).double()
            trial = root._optimize(output, rows, deadline, (.2, .18, .12, .1, .08, .05, .04, .02))
            lower[part] = torch.maximum(lower[part], trial)
    # Restrict the extra work to unresolved rows. Each original TOP1
    # objective needs a positive margin on its own complete cover.
    bands = certification_tolerance(lower.to(query.c_rows)).double()
    opened = torch.where(lower <= bands)[0]
    # Joint ranking makes the expensive cell refinement a single pass for
    # all rivals that fit in one objective batch.
    if 0 < len(opened) <= batch and deadline - monotonic() > 22.:
        rows = query.c_rows.index_select(0, opened).double()
        root._tighten(output, rows, deadline, limit=1024, layers=6)
        trial = root._optimize(output, rows, deadline, tuple(.2 * .96**k for k in range(72)))
        lower[opened] = torch.maximum(lower[opened], trial)
        pending = opened[lower[opened] <= bands[opened]]
        for index in pending[lower[pending].argsort()].tolist():
            if deadline - monotonic() <= 1.:
                break
            certified, _ = root._phase_cover(
                output, query.c_rows[index:index+1].double(), 0., bands[index],
                deadline, max_nodes=2048, inherit=True,
            )
            if certified is None:
                break
            lower[index] = certified
    _budget(deadline)
    return lower
