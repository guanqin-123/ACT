# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Express one output query and a shortlist of preactivations in a shared basis."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from math import isfinite, prod

import torch

from act.back_end.bab.root_replay import ReplayedRoot, double_root, replay_shapes
from act.back_end.replay_arithmetic import residual_upper
from act.back_end.core import Bounds, Net, get_topo_order
from act.back_end.layer_schema import LayerKind
from act.front_end.specs import InKind


@dataclass(frozen=True)
class AffineBasis:
    """Row zero is the objective. Row i+1 is the preactivation of columns[i].

    The variables are the input followed by one residual ReLU(z) - slope * z
    per unstable neuron, in topological order and then flat neuron order.
    Only the shortlisted neurons have explicit preactivation rows.
    """

    coeff: torch.Tensor
    bias: torch.Tensor
    lower: torch.Tensor
    upper: torch.Tensor
    columns: torch.Tensor
    slope: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    input_dim: int
    roundoff: torch.Tensor | None = None
    # The full residual coordinate order is invariant under ranking and
    # shortlisting. Rows store layer and flat neuron IDs respectively.
    residual_ids: torch.Tensor | None = None


class FixedPreactivations:
    """Share one shortlist of fixed-chord equations within a root solve.

    With no optimized slopes, z_i has the same affine coefficients and
    rounding budget for every output objective. Never reuse the objective,
    sign choices, cuts or pruning decisions. A different root needs a new
    cache, even if it has the same number of unstable neurons.
    """

    def __init__(self, root: ReplayedRoot):
        self._root = root
        self._rows = None

    def _restore(self, root, ids, selected, rows, backward):
        if root is not self._root:
            raise ValueError("preactivation equations belong to another root")
        if self._rows is None:
            return backward(*rows, selected)
        root.check_scope(root.source, root.net, root.boxes)
        if not torch.equal(ids, self._ids):
            raise ValueError("residual coordinates changed")
        source = self._index.index_select(0, selected)
        missing = torch.where(source < 0)[0]
        if len(missing) == len(selected):
            return backward(*rows, selected)
        # New rows must start at zero: the backward pass adds route
        # contributions in place and leaves disconnected residuals untouched.
        if len(missing):
            fresh = tuple(row.new_zeros(len(missing), *row.shape[1:]) for row in rows)
            backward(*fresh, selected.index_select(0, missing))
        source.clamp_min_(0)
        for j, (out, old) in enumerate(zip(rows, self._rows, strict=True)):
            out.copy_(old.index_select(0, source))
            if len(missing):
                out.index_copy_(0, missing, fresh[j])

    def _save(self, root, ids, selected, rows):
        if self._rows is None and root._revision is not None:
            # Neither ranking nor a write to a returned basis may modify
            # the proof used for a later objective.
            self._ids = ids.clone()
            self._index = selected.new_full((ids.size(1),), -1)
            self._index[selected] = torch.arange(len(selected), device=selected.device)
            self._rows = tuple(row.clone() for row in rows)


_AFFINE = {LayerKind.CONV2D, LayerKind.CONVTRANSPOSE2D, LayerKind.DENSE, LayerKind.ADD,
           LayerKind.FLATTEN, LayerKind.RESHAPE, LayerKind.SCALE, LayerKind.BIAS}


def _valid_root(net, order, bounds, objective, alpha) -> bool:
    """Check the box and the shapes assumed by the affine backward handlers."""
    if len(order) < 3 or len(set(order)) != len(order) or net.input_geometry is not None:
        return False
    source, spec, last = (net.by_id[i] for i in (order[0], order[1], order[-1]))
    if (source.kind != LayerKind.INPUT or spec.kind != LayerKind.INPUT_SPEC
            or spec.params["kind"] not in (InKind.BOX, InKind.LINF_BALL)
            or last.kind != LayerKind.ASSERT or len(net.preds[last.id]) != 1
            or net.preds.get(source.id) or net.preds[spec.id] != [source.id]):
        return False
    width = {lid: len(net.by_id[lid].out_vars) for lid in order}
    if (width[source.id] != width[spec.id]
            or objective.dtype not in (torch.float32, torch.float64)
            or objective.shape != (width[net.preds[last.id][0]],)
            or not objective.numel()):
        return False
    for lid in order[2:-1]:
        layer, preds = net.by_id[lid], net.preds[lid]
        if layer.kind not in _AFFINE and layer.kind != LayerKind.RELU:
            return False
        if layer.kind == LayerKind.ADD:
            bias = layer.params.get("bias")
            if len(preds) < 2 or (bias is not None and bias.numel() != width[lid]):
                return False
        elif len(preds) != 1:
            return False
        if layer.kind in (LayerKind.RESHAPE, LayerKind.CONVTRANSPOSE2D):
            try:
                replay_shapes(layer, width[preds[0]])
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                return False
        elif layer.kind == LayerKind.CONV2D:
            # The convolution handler can pad or truncate to its recorded shape.
            for key, n in (("input_shape", width[preds[0]]), ("output_shape", width[lid])):
                shape = layer.params[key]
                if len(shape) not in (3, 4) or prod(shape[-3:]) != n:
                    return False

    checks = [objective.isfinite().all()]
    for lid, box in bounds.items():
        l, u = box.lb, box.ub
        if (l.ndim < 2 or l.shape[0] != 1 or l.shape != u.shape or l.numel() != width[lid]
                or l.dtype != objective.dtype or u.dtype != objective.dtype
                or l.device != objective.device or u.device != objective.device):
            return False
        checks.append((l.isfinite() & u.isfinite() & (l <= u)).all())
    for lid, a in alpha.items():
        if (net.by_id[lid].kind != LayerKind.RELU or a.shape != (width[lid],)
                or a.device != objective.device or a.dtype != objective.dtype):
            return False
        checks.append(((a >= 0) & (a <= 1)).all())

    # Only this input box may define the domain of an unconditional proof.
    from act.back_end.verifier import seed_from_input_specs
    root = seed_from_input_specs([spec])
    for key in ("lb", "ub"):
        expected = getattr(root, key)
        if expected.ndim < 2 or expected.shape[0] != 1 or expected.numel() != width[spec.id]:
            return False
        for lid in (source.id, spec.id):
            checks.append((getattr(bounds[lid], key).flatten() == expected.flatten()).all())
    return bool(torch.stack(checks).all())


@torch.no_grad()
def build_basis(
    net: Net, bounds: dict[int, Bounds] | ReplayedRoot, objective: torch.Tensor,
    alpha: dict[int, torch.Tensor] | None = None, limit: int = 64,
    *, negative_weight: float = 1., fixed_rows: FixedPreactivations | None = None,
) -> AffineBasis | None:
    """Build rows for a single root box with unconditional ReLU input bounds.

    The first backward pass picks slopes using the objective's coefficients.
    A second pass propagates at most limit preactivation rows together, keeping
    the same slopes regardless of the signs in those rows. The identities hold
    algebraically. Raw bounds always trigger an independent FP64 replay.
    Weighting only changes which rows receive a preactivation equality.
    All residual coordinates remain in the box and in the objective.
    """
    if (type(limit) is not int or limit < 0 or type(negative_weight) not in (float, int)
            or negative_weight <= 0 or not isfinite(negative_weight)):
        return None
    try:
        order = get_topo_order(net)
        if alpha is None:
            alpha = {}
        if isinstance(bounds, ReplayedRoot):
            if bounds.net is not net:
                return None
            root = bounds
        else:
            if not _valid_root(net, order, bounds, objective, alpha):
                return None
            net, root = double_root(net, bounds)
            objective = objective.double()
            alpha = {lid: a.double() for lid, a in alpha.items()}
        if not _valid_root(net, order, root.boxes, objective, alpha):
            return None
        return _build(net, order, root, objective, alpha, limit, negative_weight,
                      None if alpha else fixed_rows)
    except torch.OutOfMemoryError:
        raise
    except (AssertionError, AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
        # A malformed graph or a shape rejected by an ACT kernel is ineligible.
        return None


def _unstable_coordinates(net, order, bounds):
    """Keep layer/flat order while avoiding a synchronizing nonzero per layer."""
    keys = [i for i in order if net.by_id[i].kind == LayerKind.RELU]
    if not keys:
        return {}, 0
    masks = [((bounds[i].lb < 0) & (bounds[i].ub > 0)).flatten() for i in keys]
    ends = list(accumulate(mask.numel() for mask in masks))
    flat = torch.where(torch.cat(masks))[0]
    splits = torch.searchsorted(flat, flat.new_tensor(ends[:-1])).tolist()
    start = offset = 0
    unstable = {}
    for lid, stop, end in zip(keys, [*splits, len(flat)], ends, strict=True):
        unstable[lid] = flat[start:stop] - offset, slice(start, stop)
        start, offset = stop, end
    return unstable, len(flat)


def _injections(selected, residual_ids):
    """Map each shortlisted row to its owner in one transfer per backward pass."""
    if not len(selected):
        return {}
    layers, order = residual_ids[0].index_select(0, selected).sort()
    groups = {}
    for index, lid in enumerate(layers.tolist()):
        if lid not in groups:
            groups[lid] = index
    starts = list(groups.values())
    return {lid: order[start:stop] for (lid, start), stop in
            zip(groups.items(), [*starts[1:], len(order)], strict=True)}


def _build(net, order, root, objective, alpha, limit, negative_weight, fixed_rows=None) -> AffineBasis | None:
    bounds = root.boxes
    input_id, output_id = order[1], net.preds[order[-1]][0]
    box = bounds[input_id]
    n = box.lb.numel()
    unstable, count = _unstable_coordinates(net, order, bounds)

    k = min(limit, count)
    coeff = objective.new_zeros(1 + k, n + count)
    bias = objective.new_zeros(1 + k)
    lo, hi, slope = (objective.new_empty(count) for _ in range(3))
    residual_ids = torch.empty((2, count), dtype=torch.long, device=objective.device)
    for lid, (ids, span) in unstable.items():
        residual_ids[0, span] = lid
        residual_ids[1, span] = ids
        lo[span] = bounds[lid].lb.flatten()[ids]
        hi[span] = bounds[lid].ub.flatten()[ids]
    width = hi - lo
    chord = hi / width
    fixed = {}
    # Track unsigned magnitudes before cancellation (including biases and
    # residual joins). These are separate from the heuristic split scores.
    roundoff = objective.new_zeros(1 + k)

    def backward(rows, shifts, budget, selected=None):
        residuals = rows[:, n:]
        injections = _injections(selected, residual_ids) if selected is not None else {}
        pending = {output_id: objective[None]} if selected is None else {}
        cut_zero = False
        for lid in get_topo_order(net, reverse=True):
            if lid in (order[0], input_id, order[-1]):
                continue
            nu = pending.pop(lid, None)
            layer, preds = net.by_id[lid], net.preds[lid]
            # A dead ReLU has no unstable coordinate to inject. During
            # the first sweep still populate slopes for all earlier layers.
            if selected is not None and nu is not None and lid in root._zero_relus:
                cut_zero = True
                continue
            if nu is not None:
                root.account(lid, nu, budget)
            if nu is None and selected is None:
                raise ValueError("disconnected objective graph")
            if layer.kind == LayerKind.RELU:
                ids, span = unstable[lid]
                inject = None
                if selected is None:
                    d = chord[span]
                    if lid in alpha:
                        d = torch.where(nu[0, ids] >= 0, alpha[lid][ids], d)
                    slope[span] = d
                    fixed[lid] = (bounds[lid].lb.flatten() >= 0).to(objective)
                    fixed[lid][ids] = d
                else:
                    inject = injections.get(lid)
                    if nu is None and inject is None:
                        continue
                # nu * ReLU(z) = nu * r + (nu * s) * z. Inject each query
                # on the z side so it has no dependence on its own residual.
                if nu is None:
                    pre = rows.new_zeros(len(rows), len(fixed[lid]))
                else:
                    residuals[:, span] = nu[:, ids]
                    pre = nu * fixed[lid]
                if inject is not None:
                    pre[inject, ids[selected[inject] - span.start]] += 1
                routes = [pre]
            elif nu is not None:
                routes, contribution = root.affine_backward(layer, nu, preds)
                shifts.add_(contribution)
            else:
                continue
            for pred, route in zip(preds, routes, strict=True):
                if route.shape != (len(rows), len(net.by_id[pred].out_vars)):
                    raise ValueError("invalid affine predecessor width")
                # ADD may alias its routes. Accumulate out of place.
                pending[pred] = pending[pred] + route if pred in pending else route
        if cut_zero and input_id not in pending:
            rows[:, :n].zero_()
        else:
            rows[:, :n] = pending.pop(input_id)
        if pending:
            raise ValueError("unconsumed backward routes")

    backward(coeff[:1], bias[:1], roundoff[:1])
    scores = coeff[0, n:].abs() * (-lo * chord)
    if negative_weight != 1. and k < count:
        # A negative coefficient pays for the full upper endpoint of the
        # residual box. Its cut can remove this cost even before a split.
        scores = torch.where(coeff[0, n:] < 0, scores * negative_weight, scores)
    selected = scores.argsort(descending=True, stable=True)[:k]
    if k:
        rows = coeff[1:], bias[1:], roundoff[1:]
        if fixed_rows is None:
            backward(*rows, selected)
        else:
            fixed_rows._restore(root, residual_ids, selected, rows, backward)
    upper = residual_upper(lo, hi, slope)
    if not torch.stack([v.isfinite().all() for v in (coeff, bias, width, scores, upper, roundoff)]).all():
        return None
    if k and fixed_rows is not None:
        fixed_rows._save(root, residual_ids, selected, rows)
    return AffineBasis(
        coeff, bias, torch.cat((box.lb.flatten(), torch.zeros_like(upper))),
        torch.cat((box.ub.flatten(), upper)), n + selected,
        slope[selected], lo[selected], hi[selected], n, roundoff, residual_ids,
    )
