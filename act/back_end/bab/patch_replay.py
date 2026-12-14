"""Independent sparse CROWN bounds for spatial conjunctions of unsafe rows.

A query on one cell only needs the receptive field of that cell. A local
transpose convolution expands a square patch, a residual join centers its
two patches, and a nonoverlapping pool doubles each spatial extent. Clip
the coefficients at the true image boundary after each expansion. All
unselected coordinates keep their independent interval enclosure.
"""
from math import prod
from time import monotonic

import torch
import torch.nn.functional as F

from act.back_end.bab.local_support import (
    cell_coordinates,
    conv_output_shape,
    patch_batch,
    patch_plan,
    patch_support,
)
from act.back_end.bab.local_support import check_deadline as _budget

# Keep the diagnostic imports used by existing local experiments.
from act.back_end.bab.phase_cover import PhaseHints as _PhaseHints  # noqa: F401
from act.back_end.bab.phase_cover import (
    PhaseSearch,
    check_root_vertices,
    cover_objective,
)
from act.back_end.bab.phase_cover import piece_vertices as _piece_vertices  # noqa: F401
from act.back_end.bab.root_replay import PhaseBatch, ReplayedRoot, double_model
from act.back_end.core import Bounds, get_topo_order
from act.back_end.layer_schema import LayerKind as K
from act.back_end.solver.solver_dual import certification_tolerance
from act.back_end.utils import pair_2d
from act.front_end.specs import OutKind


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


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


class PatchRoot(ReplayedRoot):
    """Symmetric odd convolutions and 2x2 nonoverlapping average pooling."""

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
                output_shape = conv_output_shape(layer, shape)
                # The backwards mask below grows symmetrically by one cell.
                _check(output_shape is not None and p["weight"].size(-1) in (1, 3)
                       and pair_2d(p["stride"]) == (1, 1) and output_shape[1:] == shape[1:],
                       "unsupported convolution")
                shape = output_shape
            elif layer.kind == K.AVGPOOL2D:
                _check(tuple(p["input_shape"]) == (1, *shape), "unexpected pool input")
                shape = (shape[0], shape[1] // 2, shape[2] // 2)
                _check(tuple(p["output_shape"]) == (1, *shape), "unexpected pool output")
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
        self._plans = {}
        self._max_scales = {}
        super().__init__(source, net, {order[0]: bounds, seed: bounds}, deadline)
        _check(bool(torch.stack([(b.lb.isfinite() & b.ub.isfinite() & (b.lb <= b.ub)).all()
                                 for b in self.boxes.values()]).all()), "nonfinite patch enclosure")

    def _patch_batch(self, parent):
        return min(256, self.chunk)

    def _refine(self, parent, box, deadline):
        lower, upper = (x.view(self.shapes[parent]).clone() for x in (box.lb, box.ub))
        ids = ((lower < 0) & (upper > 0) & self.needed[parent]).nonzero()
        self.refined += len(ids)
        scales = self._layer_scales()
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

    def _plan_for(self, parent):
        if parent not in self._plans:
            self._plans[parent] = patch_plan(self, parent, self.shapes)
        return self._plans[parent]

    def _patch(self, parent, channel, row, col, scales, *, alpha=None):
        return patch_support(self, self._plan_for(parent), channel, row, col, scales=scales, alpha=alpha)

    def _layer_scales(self):
        # Scale tensors are constructed once, in topological order. Cell
        # tightening changes ReLU slopes but never the rounding allowances.
        for lid, scale in self._scales.items():
            if lid not in self._max_scales:
                self._max_scales[lid] = scale.amax()
        return self._max_scales

    def _optimize(self, parent, rows, deadline, rates, *, paths=None, hints=None, on_input=None,
                  defer_choices=False):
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
            # A narrow root or sibling pair can retain every iterate.
            # Wider batches propose only the final pass.
            observe = on_input if rank or len(rows) <= 2 else None
            return self._support(parent, rows, slopes, phases=phases, rank=rank, on_input=observe)

        best = _maximize(trial, slopes, deadline, rates, phases)
        if hints is not None:
            hints.capture(slopes, phases.prices)
        if phases is None:
            return best
        return best, phases.deferred_choices() if defer_choices else phases.choices()

    def _cell_bounds(self, parent, slots, deadline, rates):
        """Price both signs only on the selected cells' receptive fields."""
        # Flat CHW cells in the same order for both signs. Integer operations
        # avoid loading the symbolic shape machinery in a fresh verifier.
        coords = cell_coordinates(slots.repeat(2), self.shapes[parent])
        scales = self._layer_scales()
        slopes = {}

        def trial(_rank):
            return self._patch(parent, *coords, scales, alpha=slopes)

        return _maximize(trial, slopes, deadline, rates)

    def _phase_cover(self, output, row, threshold, band, deadline, *, max_nodes=512,
                     inherit=False, search: PhaseSearch | None = None):
        """Prove one entire objective by exhaustive binary phase splitting.

        Each child keeps its complete decision path. An unresolved row
        without another useful split or an unfinished frontier is unknown.
        """
        _budget(deadline)
        if not self._slopes or row.shape[0] != 1:
            return None, 0
        return cover_objective(self._optimize, output, row, threshold, band, deadline,
                               max_nodes=max_nodes, residuals=self._residuals if inherit else None,
                               search=search)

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
            self._set_chord(lid, lo, hi)
            tightened += len(ids)
        return tightened

    def screen(self, deadline, *, search: PhaseSearch | None = None):
        """One strictly excluded inequality excludes the unsafe conjunction."""
        output = self.order[-2]
        recover = search is not None and search.check is not None
        proposals = {"on_input": search.propose} if recover else {}
        initial = self._support(output, self.rows, **proposals).lb
        band = certification_tolerance(self.thresholds[0].to(self.source.by_id[self.order[-1]].params["C"]))
        row = int((initial - self.thresholds[0]).argmax())
        objective = self.rows[row:row+1]
        count = 0
        lower = initial[row]
        if lower <= self.thresholds[0, row] + band[row]:
            count = self._tighten(output, objective, deadline)
            trial = self._optimize(output, objective, deadline, (.2, .15, .1, .05), **proposals)
            lower = torch.maximum(lower, trial[0])
        margin = lower - self.thresholds[0, row]
        info = dict(row=row, margin=float(margin), patch_rows=self.refined, tightened=count,
                    initial_slack=(initial-self.thresholds[0]).tolist())
        if margin.isfinite() and margin > band[row]:
            _budget(deadline)
            return True, info

        if recover:
            search.flush(deadline, force=True)
            if search.witness is not None:
                return False, info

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
                                    (.2, .15, .1, .05, .035, .02, .01), **proposals)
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
                if recover:
                    search.flush(deadline, force=True)
                    if search.witness is not None:
                        return False, info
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
                    max_nodes=8192, inherit=True, search=search,
                )
                info["phase_boxes"] = count
                if certified is not None:
                    info["certified_margin"] = float(certified - self.thresholds[0, 0])
                return certified is not None, info
        _budget(deadline)
        return False, info


@torch.no_grad()
def screen_spatial(net, bounds, deadline, *, search=None):
    """No relaxed endpoints or dual state enter this independent check."""
    return PatchRoot(net, bounds, deadline).screen(deadline, search=search)


class StridedRoot(PatchRoot):
    """Sequential convolutions with explicit zero padding before a dense head."""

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
        self.refined = 0
        self._plans = {}
        self._max_scales = {}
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
                shape = conv_output_shape(layer, shape)
                # The patch offset accounts for both padding and stride.
                # The receptive field need not divide the image evenly.
                _check(shape is not None and p["weight"].size(-1) in (1, 3)
                       and pair_2d(p["stride"])[0] in (1, 2), "unsupported strided convolution")
            else:
                _check(layer.kind == K.RELU, "unexpected spatial layer")
            _check(len(layer.out_vars) == prod(shape), "invalid feature map width")
            self.shapes[lid] = shape
            self.needed[lid] = torch.ones(shape[1:], device=bounds.lb.device, dtype=torch.bool)
        _check(dense and net.by_id[order[-1]].kind == K.ASSERT, "expected a dense head")
        ReplayedRoot.__init__(self, source, net, {order[0]: bounds, order[1]: bounds}, deadline)

    def _patch_batch(self, parent):
        return patch_batch(self._plan_for(parent))

    def _refine(self, parent, box, deadline):
        if parent in self.shapes:
            return super()._refine(parent, box, deadline)
        return ReplayedRoot._refine(self, parent, box, deadline)


@torch.no_grad()
def strided_lower_bounds(net, bounds, query, deadline, *, phase_search: PhaseSearch | None = None):
    """Re-enclose each unstable convolutional coordinate and all TOP1 rows."""
    from act.back_end.bab.affine_basis import _valid_root

    root = StridedRoot(net, bounds, deadline)
    _check(_valid_root(root.net, root.order, root.boxes, query.c_rows[0].double(), {}),
           "invalid root after patch refinement")
    lower = root.lower_bounds(query, deadline)
    ids = torch.where(lower <= certification_tolerance(lower.to(query.c_rows)).double())[0]
    output = root.order[-2]
    batch = 16
    # Reuse the original root trials before paying for cell refinement.
    # Keep proposals to one objective batch and check only if rows stay open.
    recover = (phase_search is not None and phase_search.check is not None
               and 0 < len(ids) <= batch)
    proposals = []
    for part in ids.split(batch):
        if len(part):
            rows = query.c_rows.index_select(0, part).double()
            trial = root._optimize(output, rows, deadline, (.2, .18, .12, .1, .08, .05, .04, .02),
                                   on_input=proposals.append if recover else None)
            lower[part] = torch.maximum(lower[part], trial)
    # Restrict the extra work to unresolved rows. Each original TOP1
    # objective needs a positive margin on its own complete cover.
    bands = certification_tolerance(lower.to(query.c_rows)).double()
    opened = torch.where(lower <= bands)[0]
    if proposals and len(opened) and monotonic() < deadline:
        vertices = torch.cat(proposals)
        check_root_vertices(net, bounds, vertices, query.c_rows.index_select(0, ids), phase_search, deadline)
        if phase_search.witness is not None:
            return lower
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
                deadline, max_nodes=phase_search.max_nodes if phase_search is not None else 2048,
                inherit=True, search=phase_search,
            )
            if certified is None or (phase_search is not None and phase_search.witness is not None):
                break
            lower[index] = certified
    _budget(deadline)
    return lower
