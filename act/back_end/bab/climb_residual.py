"""Row-scoped CLIMB on a shared residual basis.

For any fixed multipliers, the lower bound is additive in the signs.
Ranking uses a linear score. A fresh guarded replay is required to prune.
"""
import torch


def endpoints(prefix, q):
    w = prefix.selected[0] + q @ prefix.selected[1:]
    off = ((-prefix.slope * w - q) * prefix.lo).clamp_max(0.)
    on = (((1. - prefix.slope) * w - q) * prefix.hi).clamp_max(0.)
    return off, on


def cuts(prefix, phases, q, values):
    off, on = endpoints(prefix, q)
    change = on - off
    base = values - (change * phases).sum(1)
    return base, change


def transfer(prefix, phases, values, q, threshold, guard, *, width=256):
    floor = threshold + guard
    rows = torch.where(torch.isfinite(values) & (values <= floor))[0]
    if not len(rows):
        return values, 0
    intercept, gain = cuts(prefix, phases, q, values)
    valid = torch.isfinite(intercept) & torch.isfinite(gain).all(1)
    quality = (intercept + gain.clamp_min(0).sum(1)).masked_fill(~valid, -torch.inf)
    ids = quality.topk(min(width, len(values))).indices
    predicted = phases[rows].to(q.dtype) @ gain[ids].T + intercept[ids]
    best, src = predicted.max(1)
    promising = torch.where(best > floor)[0]
    if not len(promising):
        return values, 0
    dest = rows[promising]
    replay, _ = prefix.bound(phases[dest], q[ids[src[promising]]])
    output = values.clone()
    output[dest] = torch.where(replay.isfinite(), torch.maximum(values[dest], replay), values[dest])
    return output, len(dest)


def coarse_proposal(prefix, phases, q, values, threshold, guard):
    off, on = endpoints(prefix, q)
    costs = (torch.where(phases, on, off) - torch.minimum(on, off)).clamp_min(0.)
    order = costs.argsort(dim=1, stable=True)
    total = costs.gather(1, order).cumsum(1)
    drop = total < (.98 * (values - threshold - guard))[:, None]
    return ~torch.zeros_like(phases).scatter(1, order, drop)


def replay_partial(prefix, phases, q, retained):
    """Minimize over both endpoints of each deleted sign."""
    off, on = endpoints(prefix, q)
    worst = torch.where(retained, phases, on < off)
    return prefix.bound(worst, q)[0]


def _strict(value, threshold):
    from act.back_end.solver.solver_dual import certification_tolerance
    band = torch.maximum(certification_tolerance(threshold), certification_tolerance(value.to(threshold)))
    return value.isfinite() & ((value - threshold) > band)


def lifted_bound(prefix, cut, phases, q, retained):
    """A fresh certificate for the whole partial cube, including every completion.

    The minimizing sign for the ordinary split term can differ from the sign
    giving the widest residual interval. Take both worst cases independently.
    """
    if phases.shape != retained.shape or q.shape != phases.shape or q.shape[1] != len(prefix.lo):
        raise ValueError("one sign, keep bit and multiplier required for every split")
    off, on = endpoints(prefix, q)
    base, reduced = prefix.bound(torch.where(retained, phases, on < off), q)
    if cut is None:
        return base
    widest = ((1-prefix.slope)*prefix.hi > -prefix.slope*prefix.lo)
    extra = cut.improvement(prefix, torch.where(retained, phases, widest), reduced)
    return base + extra


def column_literals(net, bounds, basis, codec):
    """Match affine_basis._build's unstable order with the query's literal IDs."""
    from act.back_end.core import get_topo_order
    from act.back_end.layer_schema import LayerKind
    ids = []
    for lid in get_topo_order(net):
        if net.by_id[lid].kind == LayerKind.RELU:
            box = bounds[lid]
            unstable = torch.where((box.lb.flatten()<0) & (box.ub.flatten()>0))[0]
            if len(unstable):
                ids.append(unstable + codec.encode(lid, 0, 1))
    if sum(map(len, ids)) != len(basis.lower)-basis.input_dim:
        raise ValueError("inconsistent residual layout")
    return torch.cat(ids)[basis.columns-basis.input_dim]


class ResidualCores:
    """A bounded pool of root-scoped proof conditions for ONE output row."""
    def __init__(self, capacity=96, max_depth=48):
        self.capacity = capacity
        self.max_depth = max_depth
        self.bank = None
        self.partition = None
        self.checked = 0
        self.margin = float("inf")
        self.deleted = 0

    @torch.no_grad()
    def learn(self, prefix, cut, phases, q, values, threshold, columns):
        d = phases.size(1)
        if d > self.max_depth or not d:
            return
        # Limit replays per level, especially when millions of leaves close.
        pick = values.masked_fill(~_strict(values, threshold), -torch.inf).topk(min(16,len(values))).indices
        pick = pick[_strict(values[pick], threshold)]
        if not len(pick):
            return
        from act.back_end.solver.solver_dual import certification_tolerance
        signs, qs = phases[pick], q[pick]
        retained = coarse_proposal(prefix, signs, qs, values[pick], threshold,
                                   certification_tolerance(threshold))
        candidate = lifted_bound(prefix, cut, signs, qs, retained)
        ok = _strict(candidate, threshold)
        # The residual radii may have grown. A failed generalization gives
        # no new proof, even if the original fully specified lane was safe.
        ok &= retained.any(1) & ~retained.all(1)
        self.checked += len(pick)
        if not bool(ok.any()):
            return
        self.margin = min(self.margin, float((candidate[ok]-threshold).amin()))
        self.deleted += int((~retained[ok]).sum())
        signed = torch.where(signs[ok], columns[:d], -columns[:d]).masked_fill(~retained[ok],0)
        packed = torch.nn.functional.pad(signed,(0,self.max_depth-d))
        if self.bank is not None:
            packed = torch.cat((self.bank, packed))
        # Prefer shorter certified conjunctions. Duplicate rows never spend
        # the whole capacity. Library admission performs exact subsumption.
        packed = torch.unique(packed, dim=0)
        self.bank = packed[(packed!=0).sum(1).argsort(stable=True)[:self.capacity]]


def index_proofs(bank, columns):
    """Schedule a clause once, when its last required phase becomes known."""
    if bank is None:
        return {}
    device = columns.device
    positions = {int(col): i for i,col in enumerate(columns.tolist())}
    if len(positions) != len(columns) or any(c <= 0 for c in positions):
        raise ValueError("invalid literal layout")
    groups = {}
    for row in bank.tolist():
        required = [(abs(c), c > 0) for c in row if c]
        if not required or any(col not in positions for col,_ in required):
            continue
        depth = 1 + max(positions[col] for col,_ in required)
        groups.setdefault(depth, []).append([(positions[col],sign) for col,sign in required])
    compiled = {}
    for depth, clauses in groups.items():
        # Pad with a repeated required literal so padding cannot cause a hit.
        width = max(map(len,clauses))
        dense = [clause+[clause[0]]*(width-len(clause)) for clause in clauses]
        data = torch.tensor(dense,device=device,dtype=torch.long)
        compiled[depth] = (data[:,:,0], data[:,:,1].bool())
    return compiled


def covered(phases, index):
    slots, required = index
    return (phases[:,slots] == required).all(2).any(1)


class OpenProjection:
    """An exact necessary condition on the signs of ONE original objective.

    After a complete binary level, every possible violation must agree with
    at least one surviving sign vector. Forgetting columns, including columns
    missing from the next basis, can only enlarge the permitted set. Never
    update from a partial wave or the prefix of a partially processed chunk.
    """

    def __init__(self, columns, alive, margin):
        if alive.dtype != torch.bool or columns.ndim != 1 or alive.ndim != 2:
            raise ValueError("invalid sign matrix")
        if len(columns) != alive.shape[1] or not len(alive):
            raise ValueError("need at least one live cube and matching column IDs")
        self.columns = columns.clone()
        self.alive = alive.clone()
        self.margin = float(margin)

    def seed_prefix(self, new_columns, limit=12):
        """Enumerate the distinct prefixes shared with an expanded basis.

        Projecting away other signs can only enlarge the admissible set. The
        returned rows are still open and must each be bounded or split.
        """
        if not 0 <= limit <= 62:
            raise ValueError("expected at most 62 shared decisions")
        positions = {col: i for i, col in enumerate(new_columns.tolist())}
        if len(positions) != len(new_columns) or any(i <= 0 for i in positions):
            raise ValueError("invalid destination IDs")
        common = [(i, positions[c]) for i, c in enumerate(self.columns.tolist())
                  if c in positions][:limit]
        if not common:
            return None
        slots = [j for i, j in common]
        selected = set(slots)
        if len(selected) != len(slots):
            raise ValueError("duplicate source ID")
        order = new_columns.new_tensor(slots + [i for i in range(len(positions))
                                                if i not in selected])
        bits = torch.arange(len(slots), device=self.alive.device)
        source = new_columns.new_tensor([i for i, j in common])
        packed = (self.alive[:,source].long() << bits).sum(1).unique()
        signs = ((packed[:,None] >> bits) & 1).bool()
        return order, packed, signs

    def compile(self, new_columns):
        # A signed int64 key has 62 usable bits here. Keeping fewer than
        # all common columns only misses possible deductions.
        old = {int(c): i for i,c in enumerate(self.columns.tolist())}
        if len(old) != len(self.columns) or any(c<=0 for c in old):
            raise ValueError("invalid input column IDs")
        common = [(j,old[c]) for j,c in enumerate(new_columns.tolist()) if c in old][:62]
        if not common:
            return {}
        device = self.alive.device
        source = torch.tensor([i for j,i in common], device=device)
        bits = torch.arange(len(common),device=device)
        encoded = (self.alive[:,source].long()<<bits).cumsum(1).T.contiguous()
        sorted_keys = encoded.sort(1).values
        return {j+1:(k, sorted_keys[k]) for k,(j,_) in enumerate(common)}

    @staticmethod
    def match(phases, prior, item):
        # Parents are duplicated in two contiguous equal-sized blocks.
        bit, keys = item
        code = prior | (phases[:,-1].long()<<bit)
        offset = torch.searchsorted(keys,code).clamp_max(len(keys)-1)
        return code, keys[offset]==code

    def consequences(self, active):
        """Complete row-wise unit propagation, independent of branch order.

        active uses {-1,0,+1}, in this projection's original column order.
        Keep the truth table small enough that integer counts are exact.
        """
        if active.ndim != 2 or active.shape[1] != len(self.columns) or active.shape[1] > 4096:
            raise ValueError("invalid active sign table")
        live = torch.empty(len(active), dtype=torch.bool, device=active.device)
        forced = torch.empty_like(active, dtype=torch.int8)
        if not len(active):
            return live, forced
        # Each dot product sums only -1, 0 and 1. The search limits the
        # table to 1024 rows and the width to 4096, so every partial sum is
        # an exact FP64 integer. Avoid a [lanes, rows, width] temporary.
        table = self.alive.double().mul_(2.).sub_(1.)
        for start in range(0, len(active), 512):
            block = slice(start, start + 512)
            signs = active[block]
            assigned = signs.count_nonzero(1)[:, None]
            # Each disagreement subtracts two from the assigned count.
            matches = ((signs.double() @ table.T) == assigned).double()
            count = matches.sum(1)
            votes = matches @ table
            live[block] = count != 0
            # Only unanimity forces a sign. With no match, sign(0) is zero.
            forced[block] = (votes.sign() * (votes.abs() == count[:, None])).to(torch.int8)
        return live, forced


class MaskProjection:
    """Joint CLIMB support for partial assignments in arbitrary column order.

    Each bit denotes a neuron shared by the narrow and expanded bases.
    Ignoring unrepresented bits weakens the filter. A lane is incompatible
    only if *every* surviving narrow row disagrees on some assigned bit.
    This representation is local to the source objective and input box.
    """

    def __init__(self, plan, width):
        self.depths = tuple(d for d in sorted(plan) if 0 < d <= width)
        if not self.depths or len(self.depths) > 62:
            raise ValueError("expected a nonempty packed CLIMB projection")
        self.patterns = plan[self.depths[-1]][1]
        self.slots = self.patterns.new_tensor([d - 1 for d in self.depths])
        self.bits = self.patterns.new_tensor([plan[d][0] for d in self.depths])
        self.width = width

    def allowed(self, signs):
        if signs.ndim != 2 or signs.dtype != torch.int8 or signs.shape[1] < self.width:
            raise ValueError("expected a signed lane table in the expanded basis")
        active = signs.index_select(1, self.slots)
        on = ((active > 0).long() << self.bits).sum(1)
        fixed = ((active != 0).long() << self.bits).sum(1)
        return ((self.patterns[None] & fixed[:, None]) == on[:, None]).any(1)
