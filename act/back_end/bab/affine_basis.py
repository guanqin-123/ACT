# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Express one output query and a shortlist of preactivations in a shared basis."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, prod

import torch

from act.back_end.core import Bounds, Net, get_topo_order
from act.back_end.layer_schema import LayerKind
from act.back_end.solver.solver_dual import DualSolver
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


_AFFINE = {LayerKind.CONV2D, LayerKind.DENSE, LayerKind.ADD, LayerKind.FLATTEN}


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
        if layer.kind == LayerKind.CONV2D:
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

    # Reject child input boxes. The caller must supply unconditional bounds
    # for the hidden layers, whose provenance cannot be inferred from tensors.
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
    net: Net, bounds: dict[int, Bounds], objective: torch.Tensor,
    alpha: dict[int, torch.Tensor] | None = None, limit: int = 64,
    *, negative_weight: float = 1.,
) -> AffineBasis | None:
    """Build rows for a single root box with unconditional ReLU input bounds.

    The first backward pass picks slopes using the objective's coefficients.
    A second pass propagates at most limit preactivation rows together, keeping
    the same slopes regardless of the signs in those rows. The identities hold
    algebraically and are evaluated in the network's floating-point precision.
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
        if not _valid_root(net, order, bounds, objective, alpha):
            return None
        return _build(net, order, bounds, objective, alpha, limit, negative_weight)
    except torch.OutOfMemoryError:
        raise
    except (AssertionError, AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
        # A malformed graph or a shape rejected by an ACT kernel is ineligible.
        return None


def _build(net, order, bounds, objective, alpha, limit, negative_weight) -> AffineBasis | None:
    solver = DualSolver()
    registry = solver.tf._BACKWARD_REGISTRY
    input_id, output_id = order[1], net.preds[order[-1]][0]
    box = bounds[input_id]
    n = box.lb.numel()
    unstable = {}
    count = 0
    for lid in order:
        if net.by_id[lid].kind == LayerKind.RELU:
            b = bounds[lid]
            ids = torch.where((b.lb.flatten() < 0) & (b.ub.flatten() > 0))[0]
            unstable[lid] = ids, slice(count, count + len(ids))
            count += len(ids)

    k = min(limit, count)
    coeff = objective.new_zeros(1 + k, n + count)
    bias = objective.new_zeros(1 + k)
    lo, hi, slope = (objective.new_empty(count) for _ in range(3))
    for lid, (ids, span) in unstable.items():
        lo[span] = bounds[lid].lb.flatten()[ids]
        hi[span] = bounds[lid].ub.flatten()[ids]
    width = hi - lo
    chord = hi / width
    fixed = {}
    # Track unsigned magnitudes before cancellation (including biases and
    # residual joins). These are separate from the heuristic split scores.
    roundoff = objective.new_zeros(1 + k)
    sizes = {lid: torch.maximum(b.lb.abs(), b.ub.abs()).flatten() for lid, b in bounds.items()}

    def account(layer, preds, nu, budget):
        if layer.kind == LayerKind.DENSE:
            weight = layer.params["weight"].abs()
            size = weight @ sizes[preds[0]]
        elif layer.kind == LayerKind.CONV2D:
            params = layer.params
            size = torch.nn.functional.conv2d(
                sizes[preds[0]].reshape(1, *params["input_shape"][-3:]),
                params["weight"].abs(), stride=params["stride"], padding=params["padding"],
                dilation=params.get("dilation", 1), groups=params.get("groups", 1),
            ).flatten()
        elif layer.kind == LayerKind.ADD:
            size = sum(sizes[p] for p in preds)
        else:
            size = sizes[layer.id]
        bias = layer.params.get("bias")
        if bias is not None:
            addend = bias.abs().flatten()
            if layer.kind == LayerKind.CONV2D:
                addend = addend.repeat_interleave(size.numel() // addend.numel())
            size = size + addend
        # Allow for dot products, accumulation into predecessor rows and
        # absolute scales computed in floating point. Unsupported shapes fall
        # back to the original search.
        factor = 8 * torch.finfo(nu.dtype).eps * (nu.shape[1] + 2)
        budget.add_(nu.abs() @ size, alpha=factor)


    def backward(rows, shifts, selected=None):
        residuals = rows[:, n:]
        budget = roundoff[:1] if selected is None else roundoff[1:]
        pending = {output_id: objective[None]} if selected is None else {}
        for lid in get_topo_order(net, reverse=True):
            if lid in (order[0], input_id, order[-1]):
                continue
            nu = pending.pop(lid, None)
            layer, preds = net.by_id[lid], net.preds[lid]
            if nu is not None:
                account(layer, preds, nu, budget)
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
                    inject = torch.where((selected >= span.start) & (selected < span.stop))[0]
                    if nu is None and not len(inject):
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
                routes, contribution = registry[layer.kind](layer, nu, bounds, preds, len(rows))
                if contribution.shape != shifts.shape:
                    raise ValueError("invalid affine bias")
                if layer.kind in solver._AFFINE_CONTRIB_KINDS:
                    contribution = -contribution
                shifts.add_(contribution)
            else:
                continue
            for pred, route in zip(preds, routes, strict=True):
                if route.shape != (len(rows), len(net.by_id[pred].out_vars)):
                    raise ValueError("invalid affine predecessor width")
                # ADD may alias its routes. Accumulate out of place.
                pending[pred] = pending[pred] + route if pred in pending else route
        rows[:, :n] = pending.pop(input_id)
        if pending:
            raise ValueError("unconsumed backward routes")

    backward(coeff[:1], bias[:1])
    scores = coeff[0, n:].abs() * (-lo * chord)
    if negative_weight != 1. and k < count:
        # A negative coefficient pays for the full upper endpoint of the
        # residual box. Its cut can remove this cost even before a split.
        scores = torch.where(coeff[0, n:] < 0, scores * negative_weight, scores)
    selected = scores.argsort(descending=True, stable=True)[:k]
    if k:
        backward(coeff[1:], bias[1:], selected)
    upper = torch.maximum((1 - slope) * hi, -slope * lo)
    if not torch.stack([v.isfinite().all() for v in (coeff, bias, width, scores, upper, roundoff)]).all():
        return None
    return AffineBasis(
        coeff, bias, torch.cat((box.lb.flatten(), torch.zeros_like(upper))),
        torch.cat((box.ub.flatten(), upper)), n + selected,
        slope[selected], lo[selected], hi[selected], n, roundoff,
    )
