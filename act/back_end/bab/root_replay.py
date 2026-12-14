"""Independent root enclosures for affine substitution on ReLU networks.

Rebuild from the input specification. Never intersect a result with the
solver's candidate bounds. Keep one root per invocation and reuse its
unconditional bounds across objectives. Objective multipliers, residual
coordinates and sign certificates belong to the individual row.
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import copy
from math import inf, isfinite, prod
from time import monotonic

import torch
import torch.nn.functional as F

from act.back_end.bab.local_support import refine_local
from act.back_end.bab.phase_cover import PhaseChoices
from act.back_end.core import Bounds, get_topo_order
from act.back_end.dual_tf.tf_forward import _conv_args, _convtranspose2d_shapes
from act.back_end.layer_schema import LayerKind
from act.back_end.replay_arithmetic import (
    _allowance,
    _conv_rows,
    _direct_convolution,
    _lower_trial,
    _outward,
    residual_upper,
)
from act.back_end.solver.solver_dual import DualSolver, certification_tolerance
from act.back_end.utils import pair_2d
from act.front_end.specs import InKind, OutKind


def replay_shapes(layer, width):
    """Require a single example in the stored row-major layout."""
    p = layer.params
    source = layer.get_tuple("input_shape")
    target = layer.get_tuple("output_shape")
    if (not source or not target or source[0] != 1 or target[0] != 1
            or any(type(n) is not int or n <= 0 for n in source + target)
            or prod(source) != width or width != len(layer.in_vars)
            or prod(target) != len(layer.out_vars)):
        raise ValueError("invalid replay shapes")
    if layer.kind == LayerKind.RESHAPE:
        # No permutation, broadcasting, implicit batch, or dynamic dimension.
        actual = layer.get_tuple("target_shape", target)
        if (prod(target) != width or actual != target or any(type(n) is not int for n in actual)
                or p.keys() - {"input_shape", "output_shape", "target_shape"}):
            raise ValueError("expected a layout-preserving reshape")
        return source[1:], target[1:]
    if (layer.kind != LayerKind.CONVTRANSPOSE2D or len(source) != 4 or len(target) != 4
            or p.get("transposed", True) is not True):
        raise ValueError("expected a transposed convolution")
    # Use the dual operator's exact grid, groups and output-padding checks.
    return _convtranspose2d_shapes(layer)


def _transpose_operator(layer, box):
    """Return the bias-free image, accumulation length and expanded bias."""
    p = layer.params
    source, target = replay_shapes(layer, box.lb.numel())
    stride, padding, dilation, groups = _conv_args(layer)
    extra = pair_2d(p.get("output_padding", 0))
    weight, bias = p["weight"], p.get("bias")
    tensors = [box.lb, box.ub, weight] + ([] if bias is None else [bias])
    if (any(t.dtype != torch.float64 or t.device != box.lb.device for t in tensors)
            or box.lb.shape != box.ub.shape or box.lb.shape != (1, prod(source))
            or not bool(torch.stack([t.isfinite().all() for t in tensors]
                                    + [(box.lb <= box.ub).all()]).all())):
        raise ValueError("invalid transposed convolution values")

    def apply(x, w):
        y = F.conv_transpose2d(x.reshape(len(x), *source), w, None,
                               stride, padding, extra, groups, dilation)
        if tuple(y.shape[1:]) != target:
            raise ValueError("mismatched transposed convolution geometry")
        return y.flatten(1)

    # Weights have shape [Cin, Cout/groups, Kh, Kw]. Overlapping
    # scatter windows can add all input channels of the group.
    fan_in = source[0] // groups * prod(weight.shape[2:])
    sums = None
    if box.lb.is_cuda:
        from act.back_end.dual_tf.kernels import interval_transpose_sums
        sums = interval_transpose_sums(
            box.lb.reshape(1, *source), box.ub.reshape(1, *source), weight,
            groups=groups, stride=stride, padding=padding, dilation=dilation, output_padding=extra)
    return apply, fan_in, None if bias is None else bias.repeat_interleave(prod(target[1:])), sums


def _batchnorm_errors(net, order):
    """Enclose both the original BatchNorm and its stored affine decomposition.

    For an output a*x+c, charge |a-a0|*max|x| and |c-c0| at the
    corresponding affine layers. The same radii are needed on the forward
    endpoints and on every backward use of those coefficients.
    """
    errors = {}
    checks = []
    if any("batchnorm_state" in layer.params and not layer.params.get("is_batchnorm_decomposition")
           for layer in net.layers):
        raise ValueError("missing BatchNorm decomposition flag")
    for lid in order:
        layer = net.by_id[lid]
        p = layer.params
        if not p.get("is_batchnorm_decomposition"):
            continue
        if lid in errors:
            continue
        # Residual paths can be interleaved in a topological traversal.
        # Require a private SCALE -> BIAS edge, regardless of storage order.
        successors = net.succs.get(lid, ())
        if len(successors) != 1:
            raise ValueError("unpaired BatchNorm scale or bias")
        partner = net.by_id[successors[0]]
        if (layer.kind != LayerKind.SCALE or partner.kind != LayerKind.BIAS
                or net.preds[partner.id] != [lid]
                or not partner.params.get("is_batchnorm_decomposition")
                or not partner.params.get("paired_with_scale")):
            raise ValueError("unpaired BatchNorm scale or bias")
        state = p["batchnorm_state"]
        a, c = p["a"].flatten(), partner.params["c"].flatten()
        gamma, beta, mean, var = (state[k].to(a) for k in
                                 ("weight", "bias", "running_mean", "running_var"))
        eps = p["batchnorm_kwargs"]["eps"]
        shape = p["input_shape"]
        if (not isfinite(eps) or eps <= 0 or len(shape) < 2 or shape[0] != 1
                or any(t.shape != (shape[1],) for t in (gamma, beta, mean, var))
                or a.shape != c.shape or a.numel() != prod(shape)):
            raise ValueError("unsupported BatchNorm parameters")
        # Outward rounding after every elementary operation, including
        # the square root and division. Gamma and mean can have either sign.
        def step(x, direction):
            return torch.nextafter(x, torch.full_like(x, direction))
        d0, d1 = (step(step(var + eps, s).sqrt(), s) for s in (-inf, inf))
        # No bound is consumed before the combined validity check below.
        # Avoid a host round trip for every variance and denominator.
        checks.append(((var >= 0) & (d0 > 0) & d1.isfinite() & gamma.isfinite()
                       & beta.isfinite() & mean.isfinite()).all())
        lo = step(torch.minimum(gamma / d0, gamma / d1), -inf)
        hi = step(torch.maximum(gamma / d0, gamma / d1), inf)
        def distance(center, lower, upper):
            field = center.reshape(shape[1], -1)
            return step(torch.maximum((field - lower[:, None]).abs(),
                                      (field - upper[:, None]).abs()), inf).flatten()
        errors[lid] = distance(a, lo, hi)
        errors[partner.id] = distance(c,
            step(beta - step(torch.maximum(lo * mean, hi * mean), inf), -inf),
            step(beta - step(torch.minimum(lo * mean, hi * mean), -inf), inf))
    if checks and not bool(torch.stack(checks).all()):
        raise ValueError("invalid BatchNorm state or denominator")
    return errors


def _affine(layer, args):
    """Return endpoint enclosures and the unsigned scale for backward replay."""
    p = layer.params
    bias = p.get("bias")
    if layer.kind == LayerKind.ADD:
        if len(args) < 2 or any(b.lb.shape != args[0].lb.shape for b in args):
            raise ValueError("expected same-width addends")
        lo = sum(b.lb for b in args)
        hi = sum(b.ub for b in args)
        scale = sum(torch.maximum(b.lb.abs(), b.ub.abs()) for b in args)
        fan_in = len(args)
    else:
        box, = args
        if layer.kind in (LayerKind.FLATTEN, LayerKind.RESHAPE):
            if layer.kind == LayerKind.RESHAPE:
                replay_shapes(layer, box.lb.numel())
            return box, torch.maximum(box.lb.abs(), box.ub.abs())
        if layer.kind == LayerKind.AVGPOOL2D:
            shape = tuple(p["input_shape"])
            if (len(shape) != 4 or shape[0] != 1 or shape[2] % 2 or shape[3] % 2
                    or tuple(p["kernel_size"]) != (2, 2) or tuple(p["stride"]) != (2, 2)
                    or tuple(p["padding"]) != (0, 0) or p.get("ceil_mode")
                    or p.get("divisor_override") is not None):
                raise ValueError("expected nonoverlapping 2x2 average pooling")
            def pool(x):
                return F.avg_pool2d(x.reshape(shape), 2).flatten(1)
            scale = pool(torch.maximum(box.lb.abs(), box.ub.abs()))
            return _outward(pool(box.lb), pool(box.ub), _allowance(scale, 4)), scale
        if layer.kind in (LayerKind.SCALE, LayerKind.BIAS):
            scale = torch.maximum(box.lb.abs(), box.ub.abs())
            if layer.kind == LayerKind.SCALE:
                a = p["a"].flatten()
                if a.numel() != box.lb.numel():
                    raise ValueError("mismatched elementwise scale")
                x, y = box.lb * a, box.ub * a
                lo, hi, scale = torch.minimum(x, y), torch.maximum(x, y), scale * a.abs()
            else:
                c = p["c"].flatten()
                if c.numel() != box.lb.numel():
                    raise ValueError("mismatched elementwise bias")
                lo, hi, scale = box.lb + c, box.ub + c, scale + c.abs()
            return _outward(lo, hi, _allowance(scale, 1)), scale
        if layer.kind not in (LayerKind.CONV2D, LayerKind.CONVTRANSPOSE2D, LayerKind.DENSE):
            raise ValueError(f"unsupported affine layer {layer.kind}")
        weight = p["weight"]
        sums = None
        if layer.kind == LayerKind.CONVTRANSPOSE2D:
            apply, fan_in, bias, sums = _transpose_operator(layer, box)
        elif layer.kind == LayerKind.CONV2D:
            if p.get("padding_mode", "zeros") != "zeros":
                raise ValueError("convolution replay requires zero padding")
            fan_in = weight[0].numel()
            def apply(x, w):
                y = F.conv2d(x.reshape(len(x), *p["input_shape"][-3:]), w,
                             stride=p["stride"], padding=p["padding"],
                             dilation=p.get("dilation", 1), groups=p.get("groups", 1))
                if tuple(y.shape[1:]) != tuple(p["output_shape"][-3:]):
                    raise ValueError("mismatched convolution geometry")
                return y.flatten(1)
            if bias is not None:
                if bias.numel() != weight.size(0):
                    raise ValueError("mismatched convolution bias")
                bias = bias.flatten().repeat_interleave(len(layer.out_vars) // weight.size(0))
        elif layer.kind == LayerKind.DENSE and not p.get("token_wise", False):
            apply = F.linear
            fan_in = weight[0].numel()
        else:
            raise ValueError("unsupported affine layer")
        # Evaluate the two support points directly, including for a
        # singleton or a one-ULP-wide input box.
        if sums is None:
            pair = torch.cat((box.lb, box.ub))
            with _direct_convolution(pair) if layer.kind != LayerKind.DENSE else nullcontext():
                image = apply(pair, weight.clamp_min(0.)) + apply(pair.flip(0), weight.clamp_max(0.))
                lo, hi = image.chunk(2)
                scale = apply(torch.maximum(box.lb.abs(), box.ub.abs()), weight.abs())
        else:
            lo, hi, mag_lo, mag_hi = (v.flatten(1) for v in sums)
            # Each tap uses each endpoint once. Their combined absolute sum
            # dominates |W| max(|lb|, |ub|), including for negative inputs.
            # _allowance covers the extra addition as well as the FP64 FMAs.
            scale = mag_lo + mag_hi
    if bias is not None:
        if bias.numel() != lo.numel():
            raise ValueError("mismatched affine bias")
        lo, hi = lo + bias.flatten(), hi + bias.flatten()
        scale = scale + bias.abs().flatten()
    result = _outward(lo, hi, _allowance(scale, fan_in))
    if layer.kind == LayerKind.CONVTRANSPOSE2D and not bool(
            (result.lb.isfinite() & result.ub.isfinite() & (result.lb <= result.ub)).all()):
        raise ValueError("nonfinite transposed convolution image")
    return result, scale


class PhaseBatch:
    """Local ReLU decisions for each row of a spatial lower-bound replay."""

    def __init__(self, slopes, paths):
        if any(slope.ndim != 2 or slope.size(0) != len(paths) for slope in slopes.values()):
            raise ValueError("expected one phase path per objective")
        self.signs = {}
        self.prices = {k: torch.zeros_like(v) for k, v in slopes.items()}
        self.scores = {}
        entries = {}
        for lane, path in enumerate(paths):
            assigned = set()
            for lid, index, sign in path:
                if (lid not in slopes or sign not in (-1, 1) or not 0 <= index < slopes[lid].size(1)
                        or (lid, index) in assigned):
                    raise ValueError("invalid phase literal")
                assigned.add((lid, index))
                entries.setdefault(lid, []).append((lane, index, sign))
        # Avoid submitting a device write per ancestor of every child.
        for lid, items in entries.items():
            dest = self.signs[lid] = torch.zeros_like(slopes[lid], dtype=torch.int8)
            lanes, indices, signs = torch.tensor(items, device=dest.device, dtype=torch.long).T
            dest[lanes, indices] = signs.to(dest.dtype)

    def intercept(self, lid, nu, residual, rank):
        # A fixed phase has no intercept. Rank only undecided neurons.
        open_coeff = nu.clamp_max(0.)
        if lid in self.signs:
            open_coeff = torch.where(self.signs[lid] == 0, open_coeff, 0.)
        if rank:
            self.scores[lid] = ((-open_coeff.detach()) * residual).max(1)
        return open_coeff @ residual

    def route(self, lid, nu, relaxed):
        # A layer without any imposed literal is exactly the original
        # relaxation, even if a warm start supplied nonzero prices.
        if lid not in self.signs:
            return relaxed
        # On z>=0 any coefficient <=nu gives a lower bound on nu*ReLU(z).
        # On z<=0 every coefficient >=0 works. Project after rounding so
        # the stored coefficient itself satisfies the required inequality.
        phase = self.signs[lid]
        price = self.prices[lid] * nu.detach().abs()
        return torch.where(phase > 0, torch.minimum(nu - price, nu),
                           torch.where(phase < 0, price.clamp_min(0.), relaxed))

    def deferred_choices(self):
        layers = list(self.scores)
        values = torch.stack([self.scores[k].values for k in layers], 1)
        neurons = torch.stack([self.scores[k].indices for k in layers], 1)
        best, choice = values.max(1)
        selected = neurons.gather(1, choice[:, None]).flatten()
        return PhaseChoices(layers, choice, selected, best > 0)

    def choices(self):
        return [choice for _, choice in self.deferred_choices().collect()]


class ReplayedRoot:
    """One FP64 root and its absolute error scales, private to this network copy."""

    def __init__(self, source, net, candidates, deadline, max_refine_width=None):
        self.source = source
        self.net = net
        self.order = get_topo_order(net)
        input_id, spec_id = self.order[:2]
        spec = net.by_id[spec_id]
        if (net.by_id[input_id].kind != LayerKind.INPUT or spec.kind != LayerKind.INPUT_SPEC
                or spec.params["kind"] not in (InKind.BOX, InKind.LINF_BALL)
                or net.input_geometry is not None):
            raise ValueError("substitution requires an unconditional input box")
        # Require materialized endpoints. A rounded center +/- epsilon
        # computation is not evidence for the real endpoint.
        box = Bounds(spec.params["lb"].flatten(1), spec.params["ub"].flatten(1))
        for lid in (input_id, spec_id):
            b = candidates[lid]
            if (not torch.equal(b.lb.flatten(1), box.lb)
                    or not torch.equal(b.ub.flatten(1), box.ub)):
                raise ValueError("substitution cannot use a child box")
        self.boxes = {input_id: box, spec_id: box}
        self._zero_relus: set[int] = set()
        self._fixed_lower: torch.Tensor | None = None
        self._live_filters = {}
        self._scales = {}
        self._floors = {}
        self._slopes = {}
        self._residuals = {}
        self._solver = DualSolver()
        values = dict(self.boxes)
        self.width = max(len(layer.out_vars) for layer in net.layers)
        self.chunk = max(1, min(2048, (16 << 20) // self.width))
        self._passes = self.width + len(self.order) + sum(map(len, net.preds.values()))
        affine_errors = _batchnorm_errors(net, self.order)
        for lid in self.order[2:-1]:
            if monotonic() >= deadline:
                raise TimeoutError
            layer = net.by_id[lid]
            preds = net.preds[lid]
            if layer.kind in (LayerKind.RESHAPE, LayerKind.CONVTRANSPOSE2D):
                parent, = preds
                layout = (net.by_id[input_id].get_tuple("shape") if parent == spec_id
                          else net.by_id[parent].get_tuple("output_shape"))
                if layout and layout != layer.get_tuple("input_shape"):
                    raise ValueError("inconsistent predecessor layout")
            if layer.kind == LayerKind.RELU:
                parent, = preds
                b = values[parent]
                # On a single affine image of the input box, the endpoint
                # computation already gives the full independent support.
                ancestor = parent
                while (net.by_id[ancestor].kind in (LayerKind.SCALE, LayerKind.BIAS)
                       and len(net.preds[ancestor]) == 1):
                    ancestor = net.preds[ancestor][0]
                if (net.preds[ancestor] != [spec_id] and ancestor != spec_id
                        and (max_refine_width is None or b.lb.numel() <= max_refine_width)):
                    b = self._refine(parent, b, deadline)
                lo, hi = b.lb, b.ub
                scale = torch.maximum(lo.abs(), hi.abs())
                if bool((hi <= 0).all()):
                    self._zero_relus.add(lid)
                self._set_chord(lid, lo, hi)
                values[lid] = Bounds(lo.relu(), hi.relu())
            else:
                b, scale = _affine(layer, [values[p] for p in preds])
                if lid in affine_errors:
                    radius = affine_errors[lid]
                    if layer.kind == LayerKind.SCALE:
                        x = values[preds[0]]
                        radius = torch.nextafter(radius * torch.maximum(x.lb.abs(), x.ub.abs()),
                                                 torch.full_like(x.lb, inf)).flatten()
                    affine_errors[lid] = radius
                    b = _outward(b.lb, b.ub, radius)
                values[lid] = b
            if b.lb.shape != (1, len(layer.out_vars)):
                raise ValueError("unexpected affine output shape")
            self.boxes[lid] = b
            # nu @ W, nu @ bias and each path through a sequence of
            # residual joins have at most these many summands.
            passes = self._passes
            if layer.kind == LayerKind.CONVTRANSPOSE2D:
                # The adjoint dot product uses Cout/groups * Kh * Kw taps.
                passes = max(passes, layer.params["weight"][0].numel())
            self._scales[lid] = _allowance(scale.flatten(), passes)
            if lid in affine_errors:
                radius = affine_errors[lid]
                self._scales[lid] += radius + _allowance(radius, self._passes)
            # Underflow in a backward product is an absolute error in a
            # coefficient. It is multiplied by its predecessor's size,
            # not the magnitude of the (possibly subnormal) multiplier.
            mass = sum(torch.maximum(values[p].lb.abs(), values[p].ub.abs()).sum() for p in preds)
            bias = layer.params.get("bias")
            if bias is not None:
                mass += bias.abs().sum()
            self._floors[lid] = (1. + mass) * (8 * passes * torch.finfo(torch.float64).tiny)
        self._revision = self._signature()

    def _set_chord(self, lid, lo, hi):
        """Store the intercept bound for the actual rounded ReLU slope."""
        unstable = (lo < 0) & (hi > 0)
        s = torch.where(unstable, hi / (hi - lo), (lo >= 0).double())
        self._slopes[lid] = s
        self._residuals[lid] = torch.where(unstable, residual_upper(lo, hi, s), 0.).flatten()

    def _signature(self):
        """Track nested parameters without rendering or reading tensor data."""
        from collections.abc import Mapping

        trackable = True

        def stamp(value):
            nonlocal trackable
            if isinstance(value, torch.Tensor):
                # Inference tensors have no version counter. They can be
                # replayed once, but cannot establish freshness on reuse.
                if value.is_inference():
                    trackable = False
                    return None
                return id(value), value._version
            if isinstance(value, Mapping):
                # BatchNorm stores its original tensors under batchnorm_state.
                # repr would synchronize CUDA and can truncate changed entries.
                return type(value), tuple((k, stamp(v)) for k, v in value.items())
            if isinstance(value, (list, tuple)):
                return type(value), tuple(stamp(v) for v in value)
            return repr(value)

        versions = tuple((layer.id, layer.kind, tuple(net.preds.get(layer.id, ())), stamp(layer.params))
                         for net in (self.source, self.net) for layer in net.layers)
        boxes = tuple((lid, stamp(b.lb), stamp(b.ub)) for lid, b in self.boxes.items())
        return (versions, boxes) if trackable else None

    def check_scope(self, source, net, candidates):
        if (source is not self.source or net is not self.net or self._revision is None
                or self._signature() != self._revision):
            raise ValueError("mismatched or changed proof root")
        for lid in self.order[:2]:
            b = candidates[lid]
            if (not torch.equal(b.lb.flatten(1), self.boxes[lid].lb)
                    or not torch.equal(b.ub.flatten(1), self.boxes[lid].ub)):
                raise ValueError("mismatched input domain")

    def account(self, lid, nu, budget):
        """Bound local rounding on the current (already rounded) multipliers."""
        budget.add_(nu.abs() @ self._scales[lid]).add_(self._floors[lid])

    def _dense_adjoint(self, layer, a, padding=(0, 0), size=None):
        p = layer.params
        return _conv_rows(a, p["weight"], pair_2d(p["stride"]), padding, size)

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
        stride = pair_2d(p["stride"])
        if layer.id not in self._live_filters:
            pred, = self.net.preds[layer.id]
            entry = None
            if (self.net.by_id[pred].kind == LayerKind.RELU
                    and self.boxes[pred].ub.numel() == channels * prod(p["input_shape"][-2:])):
                upper = self.boxes[pred].ub.reshape(channels, -1)
                live = torch.where(~(upper <= 0.).all(1))[0]
                # Smaller reductions rarely cover the cost of the scatter.
                if len(live) <= channels * .75:
                    entry = (live, weight.index_select(1, live))
            self._live_filters[layer.id] = entry
        entry = self._live_filters[layer.id]
        if entry is None:
            return self._dense_adjoint(layer, a, padding, size)
        live, reduced = entry
        if not len(live):
            if size is None:
                return self._dense_adjoint(layer, a, padding, size)
            return a.new_zeros(len(a), channels, *size)
        dense = _conv_rows(a, reduced, stride, padding, size)
        route = a.new_zeros(len(a), channels, *dense.shape[-2:])
        return route.index_copy_(1, live, dense)

    def affine_backward(self, layer, nu, preds):
        if layer.kind == LayerKind.AVGPOOL2D:
            shape = layer.params["input_shape"]
            t = nu.reshape(len(nu), shape[1], shape[2] // 2, shape[3] // 2)
            route = t.repeat_interleave(2, 2).repeat_interleave(2, 3) * .25
            return [route.flatten(1)], nu.new_zeros(len(nu))
        if layer.kind == LayerKind.CONV2D and nu.ndim == 2:
            _, padding, dilation, groups = _conv_args(layer)
            p = layer.params
            weight = p["weight"]
            if (groups == 1 and dilation == (1, 1) and len(preds) == 1
                    and max(weight.shape[-2:]) <= 3):
                a = nu.reshape(len(nu), *p["output_shape"][-3:])
                size = tuple(p["input_shape"][-2:])
                route = self._conv_adjoint(layer, a, padding, size)
                bias = p.get("bias")
                value = nu.new_zeros(len(nu)) if bias is None else a.sum((2, 3)) @ bias.flatten()
                return [route.flatten(1)], value
        registry = self._solver.tf._BACKWARD_REGISTRY
        transposed = layer.kind == LayerKind.CONVTRANSPOSE2D
        # With a parent box the dual spatial handler shifts its intercept
        # down to price coefficient rounding. Replay needs the central value
        # for BOTH signs and already charges that error in account().
        boxes = {} if transposed else self.boxes
        with _direct_convolution(nu) if layer.kind == LayerKind.CONV2D else nullcontext():
            routes, contribution = registry[layer.kind](layer, nu, boxes, preds, len(nu))
        if transposed and (nu.dtype != torch.float64 or len(routes) != 1
                           or routes[0].shape != (len(nu), len(layer.in_vars))
                           or not bool(nu.isfinite().all() & routes[0].isfinite().all()
                                       & contribution.isfinite().all())):
            raise ValueError("invalid transposed convolution adjoint")
        if contribution.shape != (len(nu),):
            raise ValueError("invalid affine bias")
        if layer.kind in self._solver._AFFINE_CONTRIB_KINDS:
            contribution = -contribution
        return routes, contribution

    def _refine(self, parent, box, deadline):
        """Tighten both endpoints together using a fixed-slope CROWN pass.

        Each earlier ReLU has an exact representation s*z + r with
        0 <= r <= rho. For a batch of objectives the same backward
        coefficients serve both signs. Minimize/maximize each residual
        independently, then take the direct support on the input box.
        """
        ids = torch.where((box.lb[0] < 0) & (box.ub[0] > 0))[0]
        if not len(ids):
            return box
        lower, upper = box.lb.clone(), box.ub.clone()
        local = refine_local(self, parent, ids, deadline)
        if local is not None:
            lower[0, ids] = torch.maximum(lower[0, ids], local.lb)
            upper[0, ids] = torch.minimum(upper[0, ids], local.ub)
            return Bounds(lower, upper)
        # Limit each temporary route matrix to 128 MiB.
        for slots in ids.split(self.chunk):
            if monotonic() >= deadline:
                raise TimeoutError
            rows = lower.new_zeros((len(slots), lower.numel()))
            rows[torch.arange(len(slots), device=slots.device), slots] = 1.
            safe = self._support(parent, rows)
            lower[0, slots] = torch.maximum(lower[0, slots], safe.lb)
            upper[0, slots] = torch.minimum(upper[0, slots], safe.ub)
        return Bounds(lower, upper)

    def _support(self, parent, rows, alpha=None, *, phases=None, rank=False, top1_dtype=None,
                 on_input=None):
        """Enclose both signs for fixed chords or just the lower bound with alpha."""
        # TOP1 closure is restricted to fixed-slope original objectives.
        # Other callers may need both endpoints or per-row phase prices.
        if top1_dtype is not None:
            if alpha is not None or phases is not None:
                raise ValueError("fixed TOP1 replay requires unconditional chords")
            slots = torch.arange(len(rows), device=rows.device)
            settled = rows.new_empty(len(rows))
            widest = 0
        both = not alpha and top1_dtype is None
        pending = {parent: rows}
        cut_zero = False
        lo, hi, error = (rows.new_zeros(len(rows)) for _ in range(3))
        for lid in reversed(self.order[2:self.order.index(parent)+1]):
            nu = pending.pop(lid, None)
            if nu is None:
                continue
            # Consumers have paid for their bias and rounding. No input
            # coefficient survives an identically zero activation. Phase
            # multipliers can still inject terms on the preactivation side.
            if phases is None and lid in self._zero_relus:
                cut_zero = True
                continue
            layer, preds = self.net.by_id[lid], self.net.preds[lid]
            # At a complete graph cut the remaining objective depends on
            # just this layer. Its unconditional output box is a valid domain
            # for closing rows early. Never drop unresolved residual routes.
            if (top1_dtype is not None and not pending and len(nu) > 4
                    and ((layer.kind == LayerKind.ADD and nu.size(1) > widest)
                         or (layer.kind == LayerKind.RELU and lid == self.order[-3]))):
                box = self.boxes[lid]
                l, u = box.lb[0], box.ub[0]
                if layer.kind == LayerKind.RELU:
                    l, u = l.relu(), u.relu()
                else:
                    widest = nu.size(1)
                value = lo + (nu.clamp_min(0.) @ l + nu.clamp_max(0.) @ u)
                scale = nu.abs() @ torch.maximum(l.abs(), u.abs())
                guarded = _lower_trial(value, error + _allowance(scale, len(l) + len(self.order)))
                band = certification_tolerance(guarded.to(top1_dtype)).double()
                keep = torch.where(~(guarded.isfinite() & (guarded > band)))[0]
                if len(keep) < len(nu):
                    settled.index_copy_(0, slots, guarded)
                    if not len(keep):
                        return settled
                    slots = slots.index_select(0, keep)
                    nu = nu.index_select(0, keep)
                    lo, error = lo.index_select(0, keep), error.index_select(0, keep)
            self.account(lid, nu, error)
            if layer.kind == LayerKind.RELU:
                rho = self._residuals[lid]
                if phases is None:
                    lo += nu.clamp_max(0.) @ rho
                elif alpha:
                    lo += phases.intercept(lid, nu, rho, rank)
                else:
                    raise ValueError("phase replay requires lower-bound slopes")
                if both:
                    hi += nu.clamp_min(0.) @ rho
                slope = self._slopes[lid]
                if alpha and lid in alpha:
                    # For positive coefficients every lower slope in [0,1]
                    # is feasible. Negative coefficients retain the chord.
                    b = self.boxes[lid]
                    crossing = (b.lb < 0) & (b.ub > 0)
                    slope = torch.where((nu >= 0) & crossing, alpha[lid], slope)
                relaxed = nu * slope
                routes = [relaxed if phases is None else phases.route(lid, nu, relaxed)]
            else:
                routes, bias = self.affine_backward(layer, nu, preds)
                lo += bias
                if both:
                    hi += bias
            for pred, route in zip(preds, routes, strict=True):
                pending[pred] = pending[pred] + route if pred in pending else route
        seed = self.order[1]
        coeff = pending.pop(seed, None)
        if coeff is None:
            if not cut_zero:
                raise ValueError("missing input support")
            coeff = rows.new_zeros(len(lo), self.boxes[seed].lb.numel())
        if pending:
            raise ValueError("incomplete root replay")
        x = self.boxes[seed]
        l, u = x.lb[0], x.ub[0]
        if on_input is not None:
            # Give candidate recovery a fresh vertex, never a view of proof
            # coefficients or certified input endpoints.
            on_input(torch.where(coeff.detach() > 0, l, u))
        pos, neg = coeff.clamp_min(0.), coeff.clamp_max(0.)
        lo += pos @ l + neg @ u
        if both:
            hi += pos @ u + neg @ l
        scale = coeff.abs() @ torch.maximum(l.abs(), u.abs())
        error += _allowance(scale, len(l) + len(self.order))
        if top1_dtype is not None:
            return settled.index_copy_(0, slots, _lower_trial(lo, error))
        if alpha:
            return _lower_trial(lo, error)
        return _outward(lo, hi, error)

    def check_objectives(self, presolve):
        """Require the original, unsliced TOP1 class order and strict zero thresholds."""
        spec = self.net.by_id[self.order[-1]].params
        if spec["kind"] != OutKind.TOP1_ROBUST:
            raise ValueError("expected a TOP1 objective")
        rows, thresholds = presolve.c_rows, presolve.thresholds
        if (rows.ndim != 2 or rows.shape[0] != rows.shape[1] - 1 or not len(rows)
                or thresholds.shape != (1, len(rows)) or rows.dtype not in (torch.float32, torch.float64)
                or thresholds.dtype != rows.dtype or rows.device != thresholds.device
                or rows.device != self.boxes[self.order[1]].lb.device):
            raise ValueError("expected all original objective rows")
        target = int(spec["y_true"])
        if not 0 <= target < rows.size(1):
            raise ValueError("invalid target class")
        classes = torch.arange(rows.shape[1], device=rows.device)
        eye = torch.eye(rows.shape[1], device=rows.device, dtype=rows.dtype)
        expected = eye[target] - eye[classes != target]
        if not torch.equal(rows, expected) or bool(thresholds.count_nonzero()):
            raise ValueError("mismatched TOP1 objectives")

    def lower_bounds(self, presolve, deadline):
        """Check all rivals, including rows screened before alpha optimization."""
        self.check_objectives(presolve)
        rows = presolve.c_rows
        parent, = self.net.preds[self.order[-1]]
        if rows.size(1) != len(self.net.by_id[parent].out_vars):
            raise ValueError("wrong number of logits")
        if monotonic() >= deadline:
            raise TimeoutError
        if self._fixed_lower is None:
            fixed = []
            for part in rows.split(self.chunk):
                if monotonic() >= deadline:
                    raise TimeoutError
                fixed.append(self._support(parent, part.double(), top1_dtype=rows.dtype))
            lower = torch.cat(fixed)
        else:
            # The second pass can reuse the first pass's unconditional
            # enclosures. Optimized slopes and caller writes must not
            # change that vector or authorize a different input box.
            self.check_scope(self.source, self.net, self.boxes)
            lower = self._fixed_lower.clone()
        # Already-screened rows can have zero-filled alpha. A separately
        # replayed chord pass remains valid on all of them.
        if presolve.alpha_state:
            pending = torch.where(lower <= certification_tolerance(lower.to(rows)).double())[0]
            for ids in pending.split(self.chunk):
                if monotonic() >= deadline:
                    raise TimeoutError
                if not len(ids):
                    continue
                alpha = {}
                for lid, t in presolve.alpha_state.items():
                    if not isinstance(t, torch.Tensor) or t.ndim not in (2, 3):
                        continue
                    width = len(self.net.by_id[lid].out_vars)
                    if t.shape not in ((1, width), (1, 1, width), (1, len(rows), width)):
                        raise ValueError("misaligned lower slopes")
                    a = t.reshape(-1, width)
                    if len(a) > 1:
                        a = a.index_select(0, ids)
                    alpha[lid] = a.double().clamp(0., 1.)
                if alpha:
                    trial = self._support(parent, rows.index_select(0, ids).double(), alpha)
                    lower[ids] = torch.maximum(lower[ids], trial)
        if not bool(lower.isfinite().all()):
            raise ValueError("nonfinite root proof")
        if monotonic() >= deadline:
            raise TimeoutError
        if self._fixed_lower is None and not presolve.alpha_state and self._revision is not None:
            self._fixed_lower = lower.clone()
        return lower


def double_model(net):
    """Copy only the model and input specification, discarding cached candidates."""
    local = copy(net)
    local.layers = []
    local._topo_cache = {}
    for layer in net.layers:
        clone = copy(layer)
        clone.cache = {}
        clone.params = {
            key: v.to(dtype=torch.float64, copy=True) if isinstance(v, torch.Tensor) and v.is_floating_point() else v
            for key, v in layer.params.items()
        }
        local.layers.append(clone)
    local.by_id = {layer.id: layer for layer in local.layers}
    return local


@torch.no_grad()
def double_root(net, candidates, *, deadline=inf, max_refine_width=None):
    """Discard all candidate hidden bounds before independent replay."""
    local = double_model(net)
    return local, ReplayedRoot(net, local, candidates, deadline, max_refine_width)
