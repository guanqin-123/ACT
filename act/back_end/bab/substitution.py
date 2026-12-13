"""Root-row BaB on a compact affine basis for a single ReLU network.

For a prefix of selected neurons, let v be the input and unselected
residuals, and r be the selected residuals. The shared affine rows give

    f = b + d v + h r,       z = c + A v + R r.

In a child, r_i = (phase_i - slope_i) z_i with z_i between 0 and
the active upper (inactive lower) endpoint. Add q (c + A v + R r - z)
to f. For ANY q this is zero on actual network evaluations. Minimizing
over the independent v and z boxes gives a lower bound. In particular
h + q R must include dependencies between splits in different layers.

The step rule chooses candidate multipliers only. A missed deadline,
an unresolved leaf or a resource cap always returns the complete row to ACT.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from time import monotonic

import torch

from act.back_end.bab.affine_basis import AffineBasis, build_basis
from act.back_end.core import Bounds
from act.back_end.solver.solver_dual import certification_tolerance


@dataclass
class Prefix:
    bias: torch.Tensor
    matrix: torch.Tensor
    selected: torch.Tensor
    slope: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    roundoff: torch.Tensor

    @classmethod
    def make(cls, basis: AffineBasis, depth: int):
        sel = basis.columns[:depth]
        free = torch.ones_like(basis.lower, dtype=torch.bool)
        free[sel] = False
        coeff = basis.coeff[:depth+1, free]
        lower, upper = basis.lower[free], basis.upper[free]
        center = (lower + upper) * .5
        radius = torch.maximum(center - lower, upper - center)
        # Size of each *uncentered* row. A guard on the final small
        # margin alone cannot protect cancellation during centering.
        scale = basis.coeff[:depth+1].abs() @ torch.maximum(basis.lower.abs(), basis.upper.abs())
        scale += basis.bias[:depth+1].abs()
        scale[1:] += torch.maximum(basis.hi[:depth], -basis.lo[:depth])
        allowance = scale * (8 * torch.finfo(coeff.dtype).eps * (len(free) + depth + 4))
        if basis.roundoff is not None:
            allowance += basis.roundoff[:depth+1]
        return cls(basis.bias[:depth+1] + coeff @ center, coeff * radius,
                   basis.coeff[:depth+1, sel], basis.slope[:depth], basis.lo[:depth], basis.hi[:depth], allowance)

    def bound(self, phases, q):
        """Re-evaluate every trial from its actual multipliers."""
        weights = self.selected[0] + q @ self.selected[1:]
        a = phases.to(q.dtype) - self.slope
        end = torch.where(phases, self.hi, self.lo)
        reduced = self.matrix[0] + q @ self.matrix[1:]
        cost = ((a * weights - q) * end).clamp_max(0).sum(1)
        value = self.bias[0] + (q * self.bias[1:]).sum(1) + cost - reduced.abs().sum(1)
        return value - (self.roundoff[0] + q.abs() @ self.roundoff[1:]), reduced

    def trial(self, phases, warm, iterations, *, certificate=False, step_scale=.45):
        """Warm-start the sign constraints, including cross-layer residuals."""
        a = phases.to(warm.dtype) - self.slope
        h, cross = self.selected[0], self.selected[1:]
        lo = torch.where(phases, 0., self.lo)
        hi = torch.where(phases, self.hi, 0.)
        q = warm + a * h
        # Truncated fixed-point sweeps. bound() includes the full remainder.
        for _ in range(2):
            q = warm + a * (h + q @ cross)
        value, reduced = self.bound(phases, q)
        best = warm
        if certificate:
            best_q = q
        for step in range(iterations):
            free_z = self.bias[1:] - reduced.sign() @ self.matrix[1:].T
            z = free_z
            for _ in range(2):
                z = free_z + (a * z) @ cross.T
            # Proximal update for the support function of [lo, hi].
            rate = (step_scale / (step+1)**.5) * (h + q @ cross).abs() / (self.hi - self.lo)
            proposal = (warm + rate * (z - hi)).clamp_min(0) + (warm + rate * (z - lo)).clamp_max(0)
            next_q = q + (proposal - warm)
            for _ in range(2):
                next_q = proposal + a * (h + next_q @ cross)
            trial, reduced = self.bound(phases, next_q)
            better = torch.isfinite(trial) & (trial > value)
            if certificate:
                best_q = torch.where(better[:, None], next_q, best_q)
            best = torch.where(better[:, None], proposal, best)
            value = torch.where(better, trial, value)
            warm, q = proposal, next_q
        if certificate:
            return value, best, best_q
        return value, best


def rank_splits(basis, *, balance=.1):
    # Optimize each potential split independently. As a function of a
    # single multiplier the box minimum is concave, so bisect its slope.
    middle = (basis.lower + basis.upper) * .5
    radius = (basis.upper - basis.lower) * .5
    h = basis.coeff[0, basis.columns]
    c = basis.bias[1:] + basis.coeff[1:] @ middle
    d = basis.coeff[0] * radius
    a = basis.coeff[1:] * radius
    # Each preactivation is independent of its own residual.
    base = (basis.bias[0] + basis.coeff[0] @ middle - h * middle[basis.columns]
            + d[basis.columns].abs())
    gain, initial = [], []
    for phase, end in enumerate((basis.lo, basis.hi)):
        switch = (phase - basis.slope) * h
        l, u = -4*h.abs(), 4*h.abs()
        for _ in range(14):
            q = (l + u) * .5
            slope = c - ((d + q[:, None]*a).sign()*a).sum(1)
            slope -= torch.where((switch-q)*end < 0, end, 0.)
            l, u = torch.where(slope > 0, q, l), torch.where(slope > 0, u, q)
        initial.append(q - switch)
        gain.append(base - (d + q[:, None]*a).abs().sum(1) + q*c + ((switch-q)*end).clamp_max(0))
    priority = torch.minimum(*gain) + balance * torch.maximum(*gain)
    idx = priority.argsort(descending=True, stable=True)
    rows = torch.cat((idx.new_zeros(1), idx+1))
    return AffineBasis(basis.coeff[rows], basis.bias[rows], basis.lower, basis.upper,
                       basis.columns[idx], basis.slope[idx], basis.lo[idx], basis.hi[idx],
                       basis.input_dim, None if basis.roundoff is None else basis.roundoff[rows]
                       ), torch.stack(initial, 1)[idx]


@torch.no_grad()
def search(basis: AffineBasis, threshold, deadline, *, max_nodes=1_500_000,
           frontier_cap=65536, chunk=2048, iterations=2, profile=False, column_cuts=False,
           lift=None, layout=None, shifted=False, reserve=False, reuse=False, bootstrap=0, replay=False, lane_columns=False):
    """One complete binary partition per level. True requires an empty frontier."""
    start = monotonic()
    guard = certification_tolerance(threshold)
    report = dict(nodes=0, depth=0, peak=1, frontier=1, columns=basis.coeff.shape[1])
    history = []
    if replay and not reuse:
        raise ValueError("price replay needs a reusable ordered reserve")
    if replay:
        from act.back_end.bab.replay_prices import step as price_step
    if reuse and not (reserve and shifted):
        raise ValueError("price reuse requires the expanded dual")
    if reuse and not replay and len(basis.columns) > 1400:
        raise ValueError("price reuse requires a complete reserve")
    parent_prices = None
    if reuse:
        report["warm_nodes"] = 0
    if reserve and not column_cuts:
        raise ValueError("reserve bounds require column cuts")
    if reserve:
        from act.back_end.bab.tight_dual import ReserveCut
        report.update(reserve_nodes=0, reserve_pruned=0)
    large = len(basis.lower) - basis.input_dim > 2400
    cut_count = (700 if reserve and large else 440) if shifted else 160
    extra_closed = torch.zeros((), dtype=torch.long, device=basis.coeff.device) if reserve else None
    projection = None if lift is None else lift.partition
    smallest = basis.coeff.new_tensor(torch.inf)
    phases = basis.coeff.new_empty((1, 0), dtype=torch.bool)
    warm = basis.coeff.new_empty((1, 0))

    def done(reason):
        if (reason in ("nodes", "depth") and lift is not None and phases.shape[1]
                and phases.shape[1] == report["depth"] and len(phases) <= 1024
                and bool(smallest.isfinite())):
            from act.back_end.bab.climb_residual import OpenProjection
            lift.partition = OpenProjection(codes[:phases.shape[1]], phases, smallest)
        if reserve:
            report["reserve_pruned"] = int(extra_closed)
            report["column_pruned"] = int(by_cut)
        report.update(reason=reason, elapsed_s=monotonic() - start)
        if reason == "closed":
            report["min_pruned_slack"] = float(smallest)
        if profile:
            report["history"] = history
        return reason == "closed", report

    if column_cuts:
        from act.back_end.bab.tight_dual import ColumnCut
        if basis.coeff.dtype != torch.float64:
            raise ValueError("residual cuts require FP64")
        # A row can be proved without making any activation decision.
        root = Prefix.make(basis, 0)
        by_cut = torch.zeros((), dtype=torch.long, device=phases.device)
        root_cut = ColumnCut.make(basis, 0)
        initial_value = root_cut.bound(root, phases, warm)[0]
        if reserve and len(basis.columns) > 32 and initial_value - threshold <= guard:
            # A small set keeps more free coordinates available for cost
            # sharing. The wide dual can instead use positive prices.
            initial_value = torch.maximum(initial_value, root_cut.shifted(
                root, phases, warm, steps=2, damping=1., rounds=1)[0])
            if shifted and initial_value - threshold <= guard:
                stronger = ReserveCut.make(basis, 0).bound(root, phases, warm, secant=reuse)[0]
                initial_value = torch.maximum(initial_value, stronger)
                report["reserve_nodes"] = 1
                extra_closed += (stronger - threshold > torch.maximum(
                    guard, certification_tolerance(stronger.to(threshold)))) & stronger.isfinite()
        band = torch.maximum(guard, certification_tolerance(initial_value.to(threshold)))
        if bool(initial_value.isfinite() & (initial_value - threshold > band)):
            smallest = initial_value - threshold
            by_cut += 1
            report.update(nodes=1, frontier=0, column_pruned=1)
            return done("closed" if monotonic() < deadline else "time")
    if shifted and not column_cuts:
        raise ValueError("shifted bounds require column cuts")
    basis, initial = rank_splits(basis, balance=.3 if column_cuts and not shifted else .1)
    if shifted:
        from act.back_end.bab.tight_dual import rank_with_cuts
        if reserve and (large or (lane_columns and replay and len(basis.columns) >= 512)):
            from act.back_end.bab.group_rank import rank_root
            basis, initial = rank_root(basis, initial, reserve=440, horizon=24, rounds=1, limit=128)
        else:
            basis, initial = rank_with_cuts(basis, initial)
        if reuse:
            from act.back_end.bab.group_rank import permute
            # Prefer rows that directly affect the independent box bound.
            # Keep all other rows in their previous relative order.
            order = (basis.coeff[0, basis.columns] >= 0).long().argsort(stable=True)
            basis, initial = permute(basis, initial, 0, order)
        report["shifted"] = True
    start_depth = 0
    if lift is not None:
        from act.back_end.bab.climb_residual import column_literals
        net, root, codec = layout
        from act.back_end.bab.climb_residual import index_proofs, covered
        codes = column_literals(net, root, basis, codec)
        packed = codes.new_zeros(1)
        if bootstrap and projection is not None:
            seed = projection.seed_prefix(codes, bootstrap)
            if seed is not None and len(seed[1]) <= min(max_nodes, frontier_cap):
                from act.back_end.bab.group_rank import permute
                order, packed, phases = seed
                basis, initial = permute(basis, initial, 0, order)
                codes = codes.index_select(0, order)
                start_depth = phases.shape[1]
                warm = initial[:start_depth].gather(1, phases.long().T).T.contiguous()
                smallest = smallest.clamp_max(projection.margin)
                report.update(reused_depth=start_depth, reused_rows=len(phases),
                              frontier=len(phases), peak=len(phases))
        # A wider pass starts with a new partition, but certificates from
        # this exact root objective still apply by original neuron ID.
        schedule = index_proofs(lift.bank, codes)
        report["saved_bounds"] = 0
        report["projected_out"] = 0
        projection_plan = projection.compile(codes) if projection is not None else {}
    # The CLIMB seed is a complete projection for this objective. Each
    # surviving prefix now owns its own split order. A partial adaptive
    # wave must never be exported as a fixed-prefix projection.
    if (lane_columns and replay and start_depth and 512 <= len(basis.columns)
            and len(basis.columns) == len(basis.lower) - basis.input_dim):
        from act.back_end.bab.lane_columns import partition
        reason, margin = partition(
            basis, initial, phases, threshold, deadline, max_nodes, frontier_cap,
            min(chunk, 512), report, history if profile else None,
            projection_plan=projection_plan)
        smallest = torch.minimum(smallest, margin)
        extra_closed += report["lane_pruned"]
        by_cut += report["lane_pruned"]
        return done("closed" if reason == "closed" else "lane_" + reason)
    template = None
    for depth in range(max(1, start_depth), len(basis.columns)+1):
        if monotonic() >= deadline:
            return done("time")
        from_table = depth == start_depth
        if report["nodes"] + (1 if from_table else 2) * len(phases) > max_nodes:
            return done("nodes")
        problem = Prefix.make(basis, depth)
        if from_table:
            children, padded = phases, warm
        else:
            children = torch.cat((phases, phases))
            on = torch.arange(len(children), device=phases.device) >= len(phases)
            children = torch.cat((children, on[:, None]), dim=1)
            padded = torch.nn.functional.pad(warm, (0, 1)).repeat(2, 1)
            padded[:, -1] = initial[depth-1, on.long()]
        # ReserveTemplate orders the remaining residuals by split index.
        # Discard exactly the price for the new split and mirror the
        # parent permutation used by both projection filters below.
        # Transport indices, materializing prices only in the current
        # chunk. A sign-table start never has a parent price assignment.
        inherited = (None if parent_prices is None else
                     torch.arange(len(phases), device=phases.device).repeat(2))
        if projection is not None and not from_table:
            packed = packed.repeat(2)
            if depth in projection_plan:
                packed, allowed = projection.match(children, packed, projection_plan[depth])
                keep = torch.where(allowed)[0]
                skipped = len(children)-len(keep)
                report["saved_bounds"] += skipped
                report["projected_out"] += skipped
                if skipped:
                    smallest = smallest.clamp_max(projection.margin)
                    if not len(keep):
                        report.update(depth=depth,frontier=0)
                        return done("closed" if monotonic() < deadline else "time")
                    children, padded, packed = children[keep], padded[keep], packed[keep]
                    if inherited is not None:
                        inherited = inherited[keep]
        if lift is not None and depth in schedule:
            keep = torch.where(~covered(children, schedule[depth]))[0]
            skipped = len(children) - len(keep)
            report["saved_bounds"] += skipped
            if skipped:
                smallest = smallest.clamp_max(lift.margin)
                if not len(keep):
                    report.update(depth=depth, frontier=0)
                    return done("closed" if monotonic() < deadline else "time")
                children, padded = children[keep], padded[keep]
                if inherited is not None:
                    inherited = inherited[keep]
                if projection is not None:
                    packed = packed[keep]
        # Pay for the extended dual on growing waves or periodically
        # on a persistent deep path.
        reprice = (reserve and shifted and depth < len(basis.columns) and
                   ((reuse and (from_table or inherited is not None or len(children) >= 10 or depth >= 16))
                    or len(children) >= 48 or (depth >= 20 and depth % 8 == 0)))
        cheap = reprice and replay
        count = 160 if cheap else cut_count
        cut = ColumnCut.make(basis, depth, count) if column_cuts else None
        wide = None
        if reprice:
            if template is None:
                from act.back_end.bab.reserve_template import ReserveTemplate
                template = ReserveTemplate(basis)
            # The cached reserve uses a permuted free box and must be
            # paired with its own prefix. Split multipliers keep their IDs.
            wide_prefix, wide = template.make(depth, count=None if replay else 1400)
        prices = None
        scores, duals = [], []
        for i in range(0, len(children), chunk):
            if monotonic() >= deadline:
                return done("time")
            sl = slice(i, i + chunk)
            # At the last available split there is no cheaper next level.
            # Try a stronger re-bound before giving the row back to ACT.
            steps = max(iterations, 12) if depth == len(basis.columns) else iterations
            if cut is None:
                v, w = problem.trial(children[sl], padded[sl], steps)
            else:
                base, w, q = problem.trial(children[sl], padded[sl], steps,
                                           certificate=True, step_scale=8. if len(basis.columns) > 32 else .45)
                v = (cut.shifted(problem, children[sl], q, steps=2, damping=1., rounds=1)
                     if shifted and not cheap else cut.bound(problem, children[sl], q))
                if wide is not None:
                    first_band = torch.maximum(guard, certification_tolerance(v.to(threshold)))
                    pending = torch.where(~v.isfinite() | (v - threshold <= first_band))[0]
                    if len(pending) and monotonic() < deadline:
                        if reuse:
                            seed = None
                            if inherited is not None:
                                source = inherited[sl][pending]
                                seed = tuple(r[:,1:].index_select(0,source) for r in parent_prices)
                            if replay:
                                alt, proposal = price_step(
                                    wide, wide_prefix, children[sl][pending], q[pending], seed)
                            else:
                                alt, u = wide.bound(
                                    wide_prefix, children[sl][pending], q[pending],
                                    steps=3 if seed is None else 2, rate=2.5, mix=.8,
                                    seed=None if seed is None else seed[0],
                                    return_prices=True, secant=True)
                                proposal = (u,)
                            if prices is None:
                                prices = tuple(v.new_zeros(len(children),len(wide.cut.target))
                                               for _ in proposal)
                            for cache, output in zip(prices, proposal, strict=True):
                                cache.index_copy_(0, pending+i, output)
                            if seed is not None:
                                report["warm_nodes"] += len(pending)
                        else:
                            alt = wide.bound(wide_prefix, children[sl][pending], q[pending], steps=3)
                        report["reserve_nodes"] += len(pending)
                        alt_band = torch.maximum(guard, certification_tolerance(alt.to(threshold)))
                        extra_closed += (alt.isfinite() & (alt - threshold > alt_band)).sum()
                        v[pending] = torch.fmax(v[pending], alt)
                if lift is not None and i == 0 and depth <= lift.max_depth:
                    lift.learn(problem, cut, children[sl], q, v, threshold, codes)
                if profile or reserve:
                    base_band = torch.maximum(guard, certification_tolerance(base.to(threshold)))
                    cut_band = torch.maximum(guard, certification_tolerance(v.to(threshold)))
                    by_cut += ((base - threshold <= base_band) & v.isfinite()
                               & (v - threshold > cut_band)).sum()
            scores.append(v)
            duals.append(w)
            report["nodes"] += len(v)
        values = torch.cat(scores)
        # Keep ACT's strict safety margin even for the FP64 basis.
        band = torch.maximum(guard, certification_tolerance(values.to(threshold)))
        closed = values.isfinite() & (values - threshold > band)
        smallest = torch.minimum(smallest, (values - threshold).masked_fill(~closed, torch.inf).amin())
        open_rows = torch.where(~closed)[0]
        report.update(depth=depth, peak=max(report["peak"], len(open_rows)), frontier=len(open_rows))
        if profile:
            history.append(dict(depth=depth, open=len(open_rows), min_lb=float(values.min())))
            if column_cuts:
                report["column_pruned"] = int(by_cut)
        if not len(open_rows):
            return done("closed" if monotonic() < deadline else "time")
        if len(open_rows) > frontier_cap:
            return done("frontier")
        parent_prices = (None if prices is None else
                         tuple(item.index_select(0, open_rows) for item in prices))
        phases = children.index_select(0, open_rows)
        if projection is not None:
            packed = packed.index_select(0, open_rows)
        warm = torch.cat(duals).index_select(0, open_rows)
    return done("depth")


def _double_root(net, bounds):
    # Center in FP64 to reduce cancellation. Share graph topology, never
    # mutate the solver's weights, caches, or device manager defaults.
    local = copy(net)
    local.layers = []
    for layer in net.layers:
        clone = copy(layer)
        clone.cache = {}
        clone.params = {key: v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                        for key, v in layer.params.items()}
        local.layers.append(clone)
    local.by_id = {layer.id: layer for layer in local.layers}
    return local, {k: Bounds(b.lb.double(), b.ub.double()) for k, b in bounds.items()}


@torch.no_grad()
def prove_rows(net, bounds, presolve, keep, deadline, max_nodes, profile, candidates=128, *,
               column_cuts=False, row_climb=None, shifted=False, expand=False,
               reuse=False, replay=False, bias_columns=False, full_columns=False, lane_columns=False):
    """Return the unproved original indices. Failure retains the original row."""
    reports, proved = [], set()
    banks, layout = {}, None
    if row_climb is not None:
        from act.back_end.bab.climb_residual import ResidualCores
        from act.back_end.bab.climb import LiteralCodec
    if presolve.c_rows is None or presolve.thresholds is None or monotonic() >= deadline:
        return keep, reports
    try:
        local, root = _double_root(net, bounds)
        for row in keep.tolist():
            if monotonic() >= deadline or max_nodes < 2:
                break
            start = monotonic()
            alpha = {}
            for lid, t in (presolve.alpha_state or {}).items():
                if isinstance(t, torch.Tensor) and t.ndim in (2, 3):
                    alpha[lid] = (t[0] if t.ndim == 2 else t[0, 0 if t.size(1) == 1 else row]).double()
            screening = None
            if expand and column_cuts and candidates > 32 and len(keep) > 1 and max_nodes >= 8:
                # Most open rivals need only a few dominant residuals. Build
                # the expensive preactivation rows only for surviving rivals.
                seed = build_basis(local, root, presolve.c_rows[row].double(), alpha, limit=32)
                if seed is not None:
                    small_build = monotonic() - start
                    passed, screening = search(
                        seed, presolve.thresholds[0,row], deadline, max_nodes=6, iterations=1,
                        column_cuts=True, profile=profile)
                    max_nodes -= screening["nodes"]
                    if passed:
                        reports.append(dict(row=row, build_s=small_build, screen_only=True, **screening))
                        proved.add(row)
                        continue
                    if monotonic() >= deadline:
                        reports.append(dict(row=row, build_s=small_build, **screening))
                        break
                    start += screening["elapsed_s"]
            basis = build_basis(local, root, presolve.c_rows[row].double(), alpha, limit=candidates)
            if basis is None:
                reports.append(dict(row=row, reason="unsupported"))
                break
            build_s = monotonic() - start
            lift = None
            if row_climb is not None and len(basis.columns):
                # A full projection avoids auxiliary certificate searches
                # and transfers the complete surviving sign table.
                lift = ResidualCores(max_depth=0) if expand else ResidualCores()
                layout = (local, root, LiteralCodec.from_net(local))
            success, info = search(basis, presolve.thresholds[0, row], deadline,
                                   lift=lift, layout=layout, shifted=shifted, reserve=expand,
                                   max_nodes=min(max_nodes, 2048) if expand else max_nodes,
                                   iterations=1, profile=profile,
                                   chunk=2048 if basis.coeff.is_cuda else 256, column_cuts=column_cuts)
            if (expand and not success and column_cuts and monotonic() < deadline
                    and max_nodes - info["nodes"] >= 2):
                first = info
                widened = max(1400, candidates)
                residuals = len(basis.lower) - basis.input_dim
                if full_columns and reuse and replay:
                    # Full support is affordable on the image models. Bound
                    # the working set on larger graphs, keeping omitted
                    # variables in the box even when no row was allocated.
                    cap = min(5200, 48_000_000 // len(basis.lower))
                    widened = max(widened, min(cap, residuals))
                start = monotonic()
                if len(basis.columns) < residuals and widened > candidates:
                    weight = 8. if bias_columns and residuals > max(2400, widened) else 1.
                    basis = build_basis(local, root, presolve.c_rows[row].double(), alpha,
                                        limit=widened, negative_weight=weight)
                    first["expansion_weight"] = weight
                build_s += monotonic() - start
                if basis is not None:
                    first["expanded_columns"] = len(basis.columns)
                    # Replay requests the complete permuted suffix from
                    # ReserveTemplate. A truncated reserve cannot transport
                    # a price vector by dropping just its first coordinate.
                    ordered = reuse and (replay or len(basis.columns) <= 1400)
                    success, info = search(
                        basis, presolve.thresholds[0, row], deadline, max_nodes=max_nodes - first["nodes"],
                        iterations=1, profile=profile, chunk=1024 if basis.coeff.is_cuda else 256,
                        column_cuts=True, shifted=True, lift=lift, layout=layout, reserve=True,
                        reuse=ordered, bootstrap=12 if ordered else 0, replay=replay and ordered,
                        lane_columns=lane_columns and replay and ordered)
                    info["nodes"] += first["nodes"]
                    info["elapsed_s"] += first["elapsed_s"]
                    info["first_pass"] = first
            if lift is not None:
                info.update(lift_checked=lift.checked, lift_deleted=lift.deleted,
                            lift_retained=len(lift.bank) if lift.bank is not None else 0)
                if not success:
                    banks[row] = lift
            max_nodes -= info["nodes"]
            if screening is not None:
                info["screen"] = screening
                info["nodes"] += screening["nodes"]
                info["elapsed_s"] += screening["elapsed_s"]
            reports.append(dict(row=row, build_s=build_s, **info))
            if success:
                proved.add(row)
    except torch.OutOfMemoryError:
        reports.append(dict(reason="oom"))
    remaining = keep.new_tensor([i for i in keep.tolist() if i not in proved])
    if banks and monotonic() < deadline:
        row_climb.import_residual(banks, remaining)
    return remaining, reports
