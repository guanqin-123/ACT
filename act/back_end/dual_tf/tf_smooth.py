#===- act/back_end/dual_tf/tf_smooth.py - Smooth Activation Dual TF -----====#
# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.
#===---------------------------------------------------------------------===#
# Batch-aware smooth (S-shaped) activation backward.
# nu: [B, *shape] -> v_out: [B, *shape], contrib: [B].
#===---------------------------------------------------------------------===#

# Note: Gradient enablement for dual backward helpers is governed by the
# caller's torch.set_grad_enabled() context (see DualSolver.evaluate_spec).
# @torch.no_grad() decorators on these helpers were removed to allow
# gradient flow during robust training; verify_once / verify_bab paths
# remain under no_grad via their own outer guards.

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from typing import Tuple, Callable, Dict, Any, List, Final
from act.back_end.core import Bounds
from act.back_end.interval_tf.tf_mlp import (
    _sin_interval, _cos_interval, _erf_interval, _erf_outward, _widen_erf,
    _erf_value as erf,
)
from .tf_forward import (
    LinearBound, Frame, _reset_forward_box, _box_result, _concretize,
    _fwd_elementwise_planes, _intersect_boxes,
)


# ---- Shared primitives ----

def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)

def dsigmoid(x: torch.Tensor) -> torch.Tensor:
    # Avoid cancellation in 1-sigmoid(x) on the positive saturated side.
    return torch.sigmoid(x) * torch.sigmoid(-x)

def tanh(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x)

def dtanh(x: torch.Tensor) -> torch.Tensor:
    return 1 - torch.tanh(x) ** 2


_ERF_PEAK_DERIVATIVE = 2.0 / math.sqrt(math.pi)


def derf(x: torch.Tensor) -> torch.Tensor:
    return _ERF_PEAK_DERIVATIVE * torch.exp(-x * x)


def _erf_support(l, u, slope, *, up):
    """Enclose erf(x) - slope*x for the actual rounded float32 slope.

    Its only possible interior maximum is at the positive root of erf'=slope,
    and its only possible interior minimum is at the negative root. Including
    a clamped point is harmless when the residual is monotone.
    """
    a = slope.double()
    # Treat the stationary point as fixed during differentiation. Its
    # residual derivative w.r.t. position is zero at an interior extremum.
    ratio = _ERF_PEAK_DERIVATIVE / a.detach().clamp_min(torch.finfo(a.dtype).tiny)
    critical = (1 if up else -1) * ratio.log().clamp_min(0.).sqrt()
    x = torch.stack((l, u, critical.clamp(min=l, max=u)))
    y, product = torch.erf(x), a * x
    values = _erf_outward(y - product, y.abs() + product.abs(), up=up)
    return values.amax(dim=0) if up else values.amin(dim=0)


def _dual_constant_box_backward(nu: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, M: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
    BM = nu.shape[0]
    assert BM % M == 0, f"constant-box backward: nu batch {BM} not divisible by M={M}"
    B = BM // M
    v_flat = nu.flatten(start_dim=1)
    l_B = lower.flatten(start_dim=1) if lower.dim() >= 2 else lower.flatten().unsqueeze(0).expand(B, -1)
    u_B = upper.flatten(start_dim=1) if upper.dim() >= 2 else upper.flatten().unsqueeze(0).expand(B, -1)
    n = min(v_flat.shape[-1], l_B.shape[-1])
    if v_flat.shape[-1] != l_B.shape[-1]:
        v_flat = v_flat[..., :n]
        l_B = l_B[..., :n]
        u_B = u_B[..., :n]
    l = l_B.unsqueeze(1)
    u = u_B.unsqueeze(1)
    v = v_flat.view(B, M, n)
    b = torch.where(v >= 0, l, u)
    v_out = torch.zeros_like(v)
    contrib = (v * b).sum(dim=-1).view(BM)
    return v_out.view(BM, n), contrib


_SMOOTH_TANGENT_BISECTIONS: Final[int] = 40


def compute_smooth_relaxation(
    l: torch.Tensor, u: torch.Tensor,
    func: Callable[[torch.Tensor], torch.Tensor],
    dfunc: Callable[[torch.Tensor], torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enclosing planes for increasing, convex-then-concave sigmoid/tanh/erf.

    A one-sided interval uses a midpoint tangent and a chord on the appropriate
    curvature sides. Across zero, endpoint-anchored tangents are bracketed;
    reading the larger derivative at each bracket keeps the plane enclosing.
    Works element-wise on any broadcastable shape (including batched [B, n]).
    """
    from .tf_mlp import _repair_degenerate_interval
    u = _repair_degenerate_interval(l, u, "smooth_relaxation")
    widen = func is erf and _widen_erf(l) and _widen_erf(u)
    if widen:
        l, u = torch.broadcast_tensors(l.double(), u.double())
    f_l, f_u = func(l), func(u)
    width = u - l
    # Every positive width needs its actual secant. A singleton instead has
    # a zero numerator and a constant chord; only that denominator is replaced.
    k_chord = (f_u - f_l) / torch.where(width > 0, width, torch.ones_like(width))
    b_chord = f_l - k_chord * l
    midpoint = (l + u) * 0.5
    k_tangent = dfunc(midpoint)
    b_tangent = func(midpoint) - k_tangent * midpoint
    convex, concave = u <= 0, l >= 0
    crossing = ~(convex | concave)
    k_lower = torch.where(convex, k_tangent, k_chord)
    b_lower = torch.where(convex, b_tangent, b_chord)
    k_upper = torch.where(concave, k_tangent, k_chord)
    b_upper = torch.where(concave, b_tangent, b_chord)

    if bool(crossing.any()):
        l_cross = torch.where(crossing, l, -1.0)
        u_cross = torch.where(crossing, u, 1.0)
        f_left, f_right = func(l_cross), func(u_cross)
        # The upper plane is anchored at l; f' decreases on its positive
        # tangency bracket, so its left endpoint supplies a safe slope.
        lo, hi = torch.zeros_like(u_cross), u_cross
        for _ in range(_SMOOTH_TANGENT_BISECTIONS):
            mid = (lo + hi) * 0.5
            residual = dfunc(mid) * (mid - l_cross) - (func(mid) - f_left)
            lo, hi = torch.where(residual >= 0, mid, lo), torch.where(residual >= 0, hi, mid)
        chord_upper = dfunc(u_cross) * (u_cross - l_cross) >= f_right - f_left
        k_hi = torch.where(chord_upper, k_chord, dfunc(lo))

        # The lower plane is anchored at u; f' increases on the negative
        # bracket, so use its right endpoint. Non-crossing entries are ignored.
        lo, hi = l_cross, torch.zeros_like(l_cross)
        for _ in range(_SMOOTH_TANGENT_BISECTIONS):
            mid = (lo + hi) * 0.5
            residual = f_right - func(mid) - dfunc(mid) * (u_cross - mid)
            lo, hi = torch.where(residual >= 0, mid, lo), torch.where(residual >= 0, hi, mid)
        chord_lower = f_right - f_left <= dfunc(l_cross) * (u_cross - l_cross)
        k_lo = torch.where(chord_lower, k_chord, dfunc(hi))
        k_lower = torch.where(crossing, k_lo, k_lower)
        b_lower = torch.where(crossing, f_u - k_lo * u, b_lower)
        k_upper = torch.where(crossing, k_hi, k_upper)
        b_upper = torch.where(crossing, f_l - k_hi * l, b_upper)

    if widen:
        k_lower, k_upper = k_lower.float(), k_upper.float()
        b_lower = _erf_support(l, u, k_lower, up=False)
        b_upper = _erf_support(l, u, k_upper, up=True)
    return k_lower, b_lower, k_upper, b_upper


def dual_smooth_backward(
    nu: torch.Tensor, bounds: Bounds,
    planes_fn: Callable[[torch.Tensor, torch.Tensor],
                        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    M: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched smooth activation backward (sigmoid/tanh) with lazy M-broadcast.

    Same broadcast pattern as :func:`dual_relu_backward`: relaxation
    coefficients ``(k_lower, b_lower, k_upper, b_upper)`` depend on the
    bounds only (spec-agnostic) and are computed once at ``[B, 1, n]``,
    then broadcast against ``nu`` viewed at ``[B, M, n]``.

    Args:
        nu: dual variable, shape ``[B*M, *shape]``.
        bounds: layer bounds, shape ``[B, *shape]``. NOT M-expanded.
        planes_fn: builds enclosing affine planes from lower and upper bounds.
        M: spec-row multiplicity (default 1).
    """
    BM = nu.shape[0]
    assert BM % M == 0, f"dual_smooth_backward: nu batch {BM} not divisible by M={M}"
    B = BM // M

    v_flat = nu.flatten(start_dim=1)                              # [BM, n]
    l_B = bounds.lb.flatten(start_dim=1) if bounds.lb.dim() >= 2 \
          else bounds.lb.flatten().unsqueeze(0).expand(B, -1)
    u_B = bounds.ub.flatten(start_dim=1) if bounds.ub.dim() >= 2 \
          else bounds.ub.flatten().unsqueeze(0).expand(B, -1)
    n = min(v_flat.shape[-1], l_B.shape[-1])
    if v_flat.shape[-1] != l_B.shape[-1]:
        v_flat = v_flat[..., :n]
        l_B = l_B[..., :n]
        u_B = u_B[..., :n]

    l = l_B.unsqueeze(1)                                          # [B, 1, n]
    u = u_B.unsqueeze(1)                                          # [B, 1, n]
    # The curvature and degeneracy checks synchronize with the host. For
    # fixed bounds perform them during warm-up, before CUDA graph capture.
    # Never cache a differentiable plane or share it between activations.
    cacheable = not (bounds.lb.requires_grad or bounds.ub.requires_grad
                     or bounds.lb.is_inference() or bounds.ub.is_inference())
    cached = bounds.__dict__.get("_smooth_planes") if cacheable else None
    if (cached is not None and cached[0] is planes_fn and cached[1] == l.shape
            and cached[2] == (bounds.lb._version, bounds.ub._version)):
        planes = cached[3]
    else:
        planes = planes_fn(l, u)
        if cacheable and not any(t.requires_grad for t in planes):
            object.__setattr__(bounds, "_smooth_planes",
                               (planes_fn, l.shape, (bounds.lb._version, bounds.ub._version), planes))
    k_lower, b_lower, k_upper, b_upper = planes

    v = v_flat.view(B, M, n)                                      # [B, M, n] view
    v_pos = v >= 0                                                # [B, M, n]
    k = torch.where(v_pos, k_lower, k_upper)                      # broadcast → [B, M, n]
    b = torch.where(v_pos, b_lower, b_upper)

    v_out = v * k                                                 # [B, M, n]
    contrib = (v * b).sum(dim=-1).view(BM)                        # [BM]
    return v_out.view(BM, n), contrib


def _forward_smooth_planes(
    parent_boxes: List[Bounds], parent_lins: List[LinearBound],
    parent_frames: List[Frame], post_activation: bool,
    int_lb: torch.Tensor, int_ub: torch.Tensor,
    planes: Callable[[torch.Tensor, torch.Tensor],
                     Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[Bounds, Bounds, LinearBound, Frame]:
    """Compose valid scalar envelopes while retaining the caller's grad context."""
    parent, relation = parent_boxes[0], parent_lins[0]
    lin = None
    if relation.A_lb is not None and relation.A_ub is not None:
        lin = _fwd_elementwise_planes(relation, planes(parent.lb, parent.ub))
    lb, ub = int_lb, int_ub
    if lin is not None:
        linear_lb, linear_ub = _concretize(lin, parent_frames[0])
        lb, ub = _intersect_boxes(linear_lb, linear_ub, int_lb, int_ub)
    out = Bounds(lb, ub)
    stored = out if post_activation else Bounds(parent.lb, parent.ub)
    if lin is not None and not post_activation:
        return stored, out, lin, parent_frames[0]
    lin, frame = _reset_forward_box(lb, ub, lb.device, lb.dtype)
    return stored, out, lin, frame


def _smooth_handlers(
    function: Callable[[torch.Tensor], torch.Tensor],
    derivative: Callable[[torch.Tensor], torch.Tensor],
    kind: str,
) -> Tuple[Callable[..., Any], Callable[..., Any]]:
    """Create forward and backward registry adapters for one smooth activation."""
    planes = lambda l, u: compute_smooth_relaxation(l, u, function, derivative)

    @torch.no_grad()
    def forward(
        L: Any, parent_boxes: List[Bounds], parent_lins: List[LinearBound],
        parent_frames: List[Frame], preds: List[int], post_activation: bool,
        device: torch.device, dtype: torch.dtype,
    ) -> Tuple[Bounds, Bounds, LinearBound, Frame]:
        parent_box = parent_boxes[0]
        l, u = parent_box.lb, parent_box.ub
        if function is erf:
            interval = _erf_interval(l, u)
            int_lb, int_ub = interval.lb, interval.ub
        else:
            int_lb, int_ub = function(l), function(u)
        return _forward_smooth_planes(
            parent_boxes, parent_lins, parent_frames, post_activation,
            int_lb, int_ub, planes,
        )

    def backward(
        L: Any, nu: torch.Tensor, bounds_dict: Dict[int, Bounds],
        preds: List[int], M: int = 1, alpha=None,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        bounds = bounds_dict.get(L.id)
        if bounds is None:
            raise ValueError(f"backward_{kind.lower()}: layer {L.id} missing bounds in bounds_dict")
        nu_out, contrib = dual_smooth_backward(nu, bounds, planes, M)
        assert len(preds) == 1, f"{kind} expects 1 predecessor, got {len(preds)}"
        return [nu_out], contrib

    forward.__name__ = f"forward_{kind.lower()}"
    backward.__name__ = f"backward_{kind.lower()}"
    return forward, backward


forward_sigmoid, backward_sigmoid = _smooth_handlers(sigmoid, dsigmoid, "SIGMOID")
forward_tanh, backward_tanh = _smooth_handlers(tanh, dtanh, "TANH")
forward_erf, backward_erf = _smooth_handlers(erf, derf, "ERF")


# ---- SQRT ----

@torch.no_grad()
def forward_sqrt(
    L: Any, parent_boxes: List[Bounds], parent_lins: List[LinearBound],
    parent_frames: List[Frame], preds: List[int], post_activation: bool,
    device: torch.device, dtype: torch.dtype,
) -> Tuple[Bounds, Bounds, LinearBound, Frame]:
    parent_box = parent_boxes[0]
    pre_lb, pre_ub = parent_box.lb, parent_box.ub
    lo_e = torch.clamp(pre_lb, min=0.0)
    hi_e = torch.clamp(pre_ub, min=0.0)
    out = Bounds(torch.sqrt(lo_e), torch.sqrt(hi_e))
    stored = out if post_activation else Bounds(pre_lb, pre_ub)
    lin, frame = _reset_forward_box(out.lb, out.ub, device, dtype)
    return stored, out, lin, frame


def backward_sqrt(L: Any, nu: torch.Tensor, bounds_dict: Dict[int, Bounds],
                  preds: List[int], M: int = 1, alpha=None
                  ) -> Tuple[List[torch.Tensor], torch.Tensor]:
    bounds = bounds_dict.get(L.id)
    if bounds is None:
        raise ValueError(f"backward_sqrt: layer {L.id} missing bounds in bounds_dict")
    nu_out, contrib = dual_sqrt_backward(nu, bounds, M)
    assert len(preds) == 1, f"SQRT expects 1 predecessor, got {len(preds)}"
    return [nu_out], contrib


def dual_sqrt_backward(nu: torch.Tensor, bounds: Bounds, M: int = 1):
    lo_e = torch.clamp(bounds.lb, min=0.0)
    hi_e = torch.clamp(bounds.ub, min=0.0)
    return _dual_constant_box_backward(nu, torch.sqrt(lo_e), torch.sqrt(hi_e), M)


@torch.no_grad()
def forward_square(
    L: Any, parent_boxes: List[Bounds], parent_lins: List[LinearBound],
    parent_frames: List[Frame], preds: List[int], post_activation: bool,
    device: torch.device, dtype: torch.dtype,
) -> Tuple[Bounds, Bounds, LinearBound, Frame]:
    """Exact interval image of x squared, stored as an output box."""
    lower, upper = parent_boxes[0].lb, parent_boxes[0].ub
    lb = torch.where(
        (lower <= 0) & (upper >= 0), torch.zeros_like(lower),
        torch.minimum(lower.square(), upper.square()),
    )
    ub = torch.maximum(lower.square(), upper.square())
    return _box_result(lb, ub, device, dtype)


def backward_square(
    L: Any, nu: torch.Tensor, bounds_dict: Dict[int, Bounds],
    preds: List[int], M: int = 1, alpha=None,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Absorb square's exact output-box support without an unsound derivative."""
    assert len(preds) == 1, f"SQUARE expects 1 predecessor, got {len(preds)}"
    out = bounds_dict[L.id]
    nu_in, contribution = _dual_constant_box_backward(nu, out.lb, out.ub, M)
    return [nu_in], contribution


# ---- SIN ----

@torch.no_grad()
def forward_sin(
    L: Any, parent_boxes: List[Bounds], parent_lins: List[LinearBound],
    parent_frames: List[Frame], preds: List[int], post_activation: bool,
    device: torch.device, dtype: torch.dtype,
) -> Tuple[Bounds, Bounds, LinearBound, Frame]:
    parent_box = parent_boxes[0]
    pre_lb, pre_ub = parent_box.lb, parent_box.ub
    out = _sin_interval(pre_lb, pre_ub)
    stored = out if post_activation else Bounds(pre_lb, pre_ub)
    lin, frame = _reset_forward_box(out.lb, out.ub, device, dtype)
    return stored, out, lin, frame


def backward_sin(L: Any, nu: torch.Tensor, bounds_dict: Dict[int, Bounds],
                 preds: List[int], M: int = 1, alpha=None
                 ) -> Tuple[List[torch.Tensor], torch.Tensor]:
    bounds = bounds_dict.get(L.id)
    if bounds is None:
        raise ValueError(f"backward_sin: layer {L.id} missing bounds in bounds_dict")
    nu_out, contrib = dual_sin_backward(nu, bounds, M)
    assert len(preds) == 1, f"SIN expects 1 predecessor, got {len(preds)}"
    return [nu_out], contrib


def dual_sin_backward(nu: torch.Tensor, bounds: Bounds, M: int = 1):
    box = _sin_interval(bounds.lb, bounds.ub)
    return _dual_constant_box_backward(nu, box.lb, box.ub, M)


# ---- COS ----

@torch.no_grad()
def forward_cos(
    L: Any, parent_boxes: List[Bounds], parent_lins: List[LinearBound],
    parent_frames: List[Frame], preds: List[int], post_activation: bool,
    device: torch.device, dtype: torch.dtype,
) -> Tuple[Bounds, Bounds, LinearBound, Frame]:
    parent_box = parent_boxes[0]
    pre_lb, pre_ub = parent_box.lb, parent_box.ub
    out = _cos_interval(pre_lb, pre_ub)
    stored = out if post_activation else Bounds(pre_lb, pre_ub)
    lin, frame = _reset_forward_box(out.lb, out.ub, device, dtype)
    return stored, out, lin, frame


def backward_cos(L: Any, nu: torch.Tensor, bounds_dict: Dict[int, Bounds],
                 preds: List[int], M: int = 1, alpha=None
                 ) -> Tuple[List[torch.Tensor], torch.Tensor]:
    bounds = bounds_dict.get(L.id)
    if bounds is None:
        raise ValueError(f"backward_cos: layer {L.id} missing bounds in bounds_dict")
    nu_out, contrib = dual_cos_backward(nu, bounds, M)
    assert len(preds) == 1, f"COS expects 1 predecessor, got {len(preds)}"
    return [nu_out], contrib


def dual_cos_backward(nu: torch.Tensor, bounds: Bounds, M: int = 1):
    box = _cos_interval(bounds.lb, bounds.ub)
    return _dual_constant_box_backward(nu, box.lb, box.ub, M)


# ---- QUANTIZE / QDQ real-valued map ----

_AFFINE_QDQ = ContextVar("affine_qdq", default=False)


@contextmanager
def quantize_affine():
    """Route a separate dual sweep through quantizers.

    A scalar interval alone can be tighter at its endpoints. Keep that sweep
    as the default and use these planes to expose correlations across a QDQ.
    """
    token = _AFFINE_QDQ.set(True)
    try:
        yield
    finally:
        _AFFINE_QDQ.reset(token)


def _qdq_image(L: Any, bounds: Bounds):
    """Compute the monotone image, broadcasting parameters across lanes.

    The converter expands per-axis scales to one flattened *sample*. Scalar
    parameters, including the code range, need no activation-sized arrays.
    """
    p = L.params
    if bounds.lb.shape != bounds.ub.shape:
        raise ValueError("QDQ interval endpoints have different shapes")
    B = bounds.lb.shape[0] if bounds.lb.ndim >= 2 else 1
    lo, hi = bounds.lb.reshape(B, -1), bounds.ub.reshape(B, -1)
    qmin, qmax = float(p["qmin"]), float(p["qmax"])
    if not (qmin.is_integer() and qmax.is_integer() and qmin <= qmax):
        raise ValueError("QDQ requires an ordered integral code range")

    def param(x):
        v = x.to(lo).reshape(-1)
        if v.numel() in (1, lo.shape[1]):
            return v.unsqueeze(0)
        if v.numel() == lo.numel():
            return v.reshape_as(lo)
        raise ValueError(f"QDQ parameter size {v.numel()} incompatible with {tuple(lo.shape)}")

    s, z = p["scale"], p["zero_point"]
    scale, zp = param(s), param(z)
    # Validation is data-independent. Avoid synchronizing every activation in
    # every backward sweep or checking a CUDA scalar inside graph capture.
    cache = getattr(L, "cache", None)
    key = None if s.is_inference() or z.is_inference() else (
        s._version, z._version, lo.device, lo.dtype, qmin, qmax)
    prev = cache.get("_qdq_valid") if cache is not None else None
    if (prev is None or key is None or prev[0] is not s or prev[1] is not z or prev[2] != key):
        if not bool((torch.isfinite(scale) & (scale > 0)).all() &
                    ((zp >= qmin) & (zp <= qmax) & (zp == zp.round())).all()):
            raise ValueError("QDQ requires positive finite scales and in-range integer zero points")
        if cache is not None and key is not None:
            cache["_qdq_valid"] = (s, z, key)
    # NaN or inverted boxes cannot establish a singleton. Retain the full
    # quantizer range for that coordinate, including when an endpoint is infinite.
    ordered = lo <= hi
    # Rounding x/s to a floating half-integer can make ties-to-even choose
    # the wrong code relative to the real quotient. Enclose both sides of
    # that transition, allowing also for a rounded reciprocal and multiply.
    # An exact power-of-two scale changes only the exponent near any tie.
    f = torch.finfo(lo.dtype)
    exact = torch.frexp(scale)[0] == .5
    step = torch.where(exact, 0., 4 * f.eps * torch.ones_like(scale))
    low_code, high_code = qmin - zp, qmax - zp

    def endpoint(x, direction):
        ratio = x / scale
        pad = torch.where(torch.isfinite(ratio), ratio.abs(), 0.) * step
        code = torch.round(ratio + direction * pad).clamp(min=low_code, max=high_code)
        value = scale * code
        # A representable code times the scale may need one more ulp to
        # include the real dequantized value. Zero remains exactly zero.
        neighbor = torch.nextafter(value.detach(), torch.full_like(scale, direction * torch.inf))
        if value.requires_grad:
            # nextafter has no autograd derivative. Treat only its one-ulp
            # correction as fixed during a differentiable sweep.
            neighbor = torch.where(torch.isfinite(value),
                                   neighbor + (value - value.detach()), neighbor)
        return torch.where(exact | (code == 0), value, neighbor)

    a = endpoint(torch.where(ordered, lo, -torch.inf), -1.)
    b = endpoint(torch.where(ordered, hi, torch.inf), 1.)
    return lo, hi, scale, a, b


def _qdq_planes(lo, hi, scale, a, b):
    """Return monotone lower/upper affine supports of a saturated staircase.

    Let [a,b] be the endpoint image and e the half-step plus rounding guard.
    Except at the top code, Q(x) >= x-e, so Q(x) >= min(b, x-e).
    Also Q(x) >= a. A lower line of slope k in [0,1] can start at
    (a+e,a) if its height at hi is at most b. Reflect for the upper line.
    This needs no enumeration of thresholds or floating point comparisons
    that distinguish the two tie-to-even directions.
    """
    f = torch.finfo(lo.dtype)
    mag = torch.maximum(scale, torch.maximum(a.abs(), b.abs()))
    # In the non-clipped range both x and s*round(x/s) are O(mag).
    # Allow for the division, product, and for rounding the supporting lines.
    guard = (8 * f.eps) * mag + 8 * f.tiny
    err = scale * .5 + guard
    width = b - a
    live = (torch.isfinite(lo) & torch.isfinite(hi) & (lo < hi)
            & torch.isfinite(width) & (width > scale * .5) & (scale >= f.tiny))
    denom = torch.where(live, width, 1.)
    lower = denom / torch.maximum(denom, hi - (a + err))
    upper = denom / torch.maximum(denom, b - err - lo)
    # Explicitly cap both intercepts using the actual rounded slope.
    c_lo = torch.minimum((1. - lower) * a - lower * err, b - lower * hi) - guard
    c_hi = torch.maximum((1. - upper) * b + upper * err, a - upper * lo) + guard
    live = live & torch.isfinite(c_lo) & torch.isfinite(c_hi)
    return (torch.where(live, lower, 0.), torch.where(live, c_lo, a),
            torch.where(live, upper, 0.), torch.where(live, c_hi, b))


@torch.no_grad()
def forward_quantize(
    L: Any, parent_boxes: List[Bounds], parent_lins: List[LinearBound],
    parent_frames: List[Frame], preds: List[int], post_activation: bool,
    device: torch.device, dtype: torch.dtype,
) -> Tuple[Bounds, Bounds, LinearBound, Frame]:
    parent_box = parent_boxes[0]
    pre_lb, pre_ub = parent_box.lb, parent_box.ub
    _, _, _, a, b = _qdq_image(L, parent_box)
    out = Bounds(a.reshape_as(pre_lb), b.reshape_as(pre_ub))
    stored = out if post_activation else Bounds(pre_lb, pre_ub)
    lin, frame = _reset_forward_box(out.lb, out.ub, device, dtype)
    return stored, out, lin, frame


def backward_quantize(L: Any, nu: torch.Tensor, bounds_dict: Dict[int, Bounds],
                      preds: List[int], M: int = 1, alpha=None
                      ) -> Tuple[List[torch.Tensor], torch.Tensor]:
    bounds = bounds_dict.get(L.id)
    if bounds is None:
        raise ValueError(f"backward_quantize: layer {L.id} missing bounds in bounds_dict")
    nu_out, contrib = dual_quantize_backward(L, nu, bounds, M)
    assert len(preds) == 1, f"QUANTIZE expects 1 predecessor, got {len(preds)}"
    return [nu_out], contrib


def dual_quantize_backward(L: Any, nu: torch.Tensor, bounds: Bounds, M: int = 1):
    lo, hi, scale, a, b = _qdq_image(L, bounds)
    if (M < 1 or len(nu) % M or len(lo) not in (1, len(nu) // M)
            or nu.flatten(1).shape[1] != lo.shape[1]):
        raise ValueError("QDQ objective and preactivation dimensions do not align")
    if not _AFFINE_QDQ.get() or lo.dtype not in (torch.float32, torch.float64):
        return _dual_constant_box_backward(nu, a, b, M)
    k_lo, b_lo, k_hi, b_hi = _qdq_planes(lo, hi, scale, a, b)
    v = nu.reshape(len(nu) // M, M, -1)
    pos = v >= 0
    slope = torch.where(pos, k_lo[:, None], k_hi[:, None])
    bias = torch.where(pos, b_lo[:, None], b_hi[:, None])
    return (v * slope).reshape(len(nu), -1), (v * bias).sum(-1).reshape(-1)


if __name__ == "__main__":
    from act.util.device_manager import initialize_device, get_default_device, get_default_dtype

    for dtype_name in ("float32", "float64"):
        initialize_device("cpu", dtype_name)
        device, dtype = get_default_device(), get_default_dtype()
        lower = torch.tensor(
            [-3., 1., -1., -5., -.1, 0., -5e-13, 1e-13, -2e-13],
            device=device, dtype=dtype,
        )
        upper = torch.tensor(
            [-1., 3., 2., .1, 5., 0., -1e-13, 5e-13, 5e-13],
            device=device, dtype=dtype,
        )
        fractions = torch.linspace(0., 1., 9, device=device, dtype=dtype)
        points = lower[:, None] + (upper - lower)[:, None] * fractions
        tolerance = 64 * torch.finfo(dtype).eps
        for function, derivative in ((sigmoid, dsigmoid), (tanh, dtanh), (erf, derf)):
            k_lo, b_lo, k_hi, b_hi = compute_smooth_relaxation(lower, upper, function, derivative)
            concrete = function(points)
            scale = torch.maximum(function(lower).abs(), function(upper).abs()).clamp_min(torch.finfo(dtype).tiny)
            assert ((k_lo[:, None] * points + b_lo[:, None]) <= concrete + tolerance * scale[:, None]).all()
            assert ((k_hi[:, None] * points + b_hi[:, None]) >= concrete - tolerance * scale[:, None]).all()
