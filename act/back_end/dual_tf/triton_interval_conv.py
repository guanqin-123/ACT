# ACT: Abstract Constraint Transformer
# Copyright (C) 2025- ACT Team
# Licensed under AGPLv3+; distributed without warranty.

"""CUDA centre-radius convolution for the interval abstract domain."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from act.back_end.dual_tf.kernels import ConvGeometry


@triton.jit
def _window(m, k, HW: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
            C: tl.constexpr, OH: tl.constexpr, OW: tl.constexpr,
            KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
            PH: tl.constexpr, PW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr):
    image = m // (OH * OW)
    y = (m // OW % OH) * SH - PH + (k // KW % KH) * DH
    x = (m % OW) * SW - PW + (k % KW) * DW
    base = (image.to(tl.int64) * C + k // (KH * KW)) * HW
    return base + y * W + x, (0 <= y) & (y < H) & (0 <= x) & (x < W)


@triton.jit
def _limbs(value):
    # Truncate towards zero twice: the three BF16 limbs all have the input's
    # sign and preserve its FP32 mantissa (away from subnormals).
    hi = (value.to(tl.uint32, bitcast=True) & 0xFFFF0000).to(tl.float32, bitcast=True)
    rem = value - hi
    mid = (rem.to(tl.uint32, bitcast=True) & 0xFFFF0000).to(tl.float32, bitcast=True)
    return hi.to(tl.bfloat16), mid.to(tl.bfloat16), (rem - mid).to(tl.bfloat16)


@triton.jit
def _radius_dot(r, w, acc):
    # All six products are nonnegative for nonnegative radii. The omitted
    # products are below FP32 rounding scale; no TF32 is used.
    rh, rm, rl = _limbs(r)
    wh, wm, wl = _limbs(w)
    acc = tl.dot(rl, wh, acc)
    acc = tl.dot(rm, wm, acc)
    acc = tl.dot(rh, wl, acc)
    acc = tl.dot(rm, wh, acc)
    acc = tl.dot(rh, wm, acc)
    return tl.dot(rh, wh, acc)


@triton.jit
def _fast_conv(
    Centre, Radius, Weight, Bias, Lower, Upper, N,
    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr, O: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    DH: tl.constexpr, DW: tl.constexpr, HAS_BIAS: tl.constexpr, SPREAD_ONLY: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pixels = N * OH * OW
    terms: tl.constexpr = C * KH * KW
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    oc = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    zero = tl.full((BM, BN), 0, tl.float32)
    centre, spread = zero, zero
    for start in range(tl.cdiv(terms, BK)):
        k = start * BK + kk
        addr, valid = _window(m[:, None], k[None, :], H * W, H, W, C, OH, OW, KH, KW,
                              SH, SW, PH, PW, DH, DW)
        mask = valid & (m[:, None] < pixels) & (k[None, :] < terms)
        w = tl.load(Weight + oc[None, :] * terms + k[:, None],
                    (k[:, None] < terms) & (oc[None, :] < O), 0)
        r = tl.load(Radius + addr, mask, 0)
        # Keep the small limbs in the tile-local accumulator. Carrying the
        # running total through each MMA repeatedly rounds those limbs away.
        spread += _radius_dot(r, tl.abs(w), zero)
        if not SPREAD_ONLY:
            c = tl.load(Centre + addr, mask, 0)
            centre += tl.dot(c, w, zero, input_precision="bf16x6")
    dest = (m.to(tl.int64) // (OH * OW) * O)[:, None] * (OH * OW)
    dest += oc[None, :] * (OH * OW) + (m % (OH * OW))[:, None]
    mask = (m[:, None] < pixels) & (oc[None, :] < O)
    if SPREAD_ONLY:
        tl.store(Lower + dest, spread, mask)
    else:
        if HAS_BIAS:
            centre += tl.load(Bias + oc, oc < O, 0)[None, :]
        tl.store(Lower + dest, centre - spread, mask)
        tl.store(Upper + dest, centre + spread, mask)


@triton.jit
def _rounded_conv(
    First, Second, Weight, Bias, Lower, Upper, N,
    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr, O: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    SH: tl.constexpr, SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
    DH: tl.constexpr, DW: tl.constexpr, HAS_BIAS: tl.constexpr, ENDPOINTS: tl.constexpr,
    FACTOR: tl.constexpr, FLOOR: tl.constexpr, U: tl.constexpr, TINY: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pixels = N * OH * OW
    terms: tl.constexpr = C * KH * KW
    dtype: tl.constexpr = Weight.dtype.element_ty
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    oc = tl.program_id(1) * BN + tl.arange(0, BN)
    centre = tl.full((BM, BN), 0, dtype)
    if HAS_BIAS:
        centre += tl.load(Bias + oc, oc < O, 0)[None, :]
    abs_centre = tl.abs(centre)
    spread = tl.full((BM, BN), 0, dtype)
    abs_spread = tl.full((BM, BN), 0, dtype)
    for k in range(terms):
        addr, valid = _window(m, k, H * W, H, W, C, OH, OW, KH, KW, SH, SW, PH, PW, DH, DW)
        mask = valid & (m < pixels)
        w = tl.load(Weight + oc * terms + k, oc < O, 0)
        c = tl.load(First + addr, mask, 0)
        r = tl.load(Second + addr, mask, 0)
        if ENDPOINTS:
            l, h = c, r
            l2, h2 = l * 0.5, h * 0.5
            c = l2 + h2
            # Cover centre rounding and subnormal errors in the two halvings.
            slack = libdevice.mul_ru(tl.maximum(tl.abs(l), tl.abs(h)), tl.full((), 2 * U, dtype))
            slack = libdevice.add_ru(slack, tl.full((), 4 * TINY, dtype))
            r = libdevice.add_ru(libdevice.sub_ru(h2, l2), slack)
        centre = tl.fma(c[:, None], w[None, :], centre)
        abs_centre = tl.fma(tl.abs(c)[:, None], tl.abs(w)[None, :], abs_centre)
        spread = tl.fma(r[:, None], tl.abs(w)[None, :], spread)
        if ENDPOINTS:
            abs_spread = tl.fma(tl.abs(r)[:, None], tl.abs(w)[None, :], abs_spread)
    # Symbolic lower/upper coefficients need not be individually ordered.
    e = libdevice.add_ru(abs_centre, abs_spread if ENDPOINTS else spread)
    error = libdevice.add_ru(libdevice.mul_ru(e, tl.full((), FACTOR, dtype)),
                             tl.full((), FLOOR, dtype))
    widened = libdevice.add_ru(spread, error)
    finite = (e < float("inf")) & (tl.abs(centre) < float("inf"))
    dest = (m.to(tl.int64) // (OH * OW) * O)[:, None] * (OH * OW)
    dest += oc[None, :] * (OH * OW) + (m % (OH * OW))[:, None]
    mask = (m[:, None] < pixels) & (oc[None, :] < O)
    tl.store(Lower + dest, tl.where(finite, libdevice.sub_rd(centre, widened), -float("inf")), mask)
    tl.store(Upper + dest, tl.where(finite, libdevice.add_ru(centre, widened), float("inf")), mask)


def _outputs(source: torch.Tensor, weight: torch.Tensor, geometry: ConvGeometry) -> torch.Tensor:
    """Allocate a contiguous NCHW output for this convolution."""
    kh, kw = weight.shape[-2:]
    sh, sw = geometry.stride
    ph, pw = geometry.padding
    dh, dw = geometry.dilation
    n, _, h, w = source.shape
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    return source.new_empty((n, weight.shape[0], oh, ow))


def _shape_args(source: torch.Tensor, weight: torch.Tensor, output: torch.Tensor,
                geometry: ConvGeometry) -> tuple[int, ...]:
    return (*source.shape, *output.shape[1:], *weight.shape[-2:],
            *geometry.stride, *geometry.padding, *geometry.dilation)


def centre_radius_conv(
    inputs: tuple[torch.Tensor, torch.Tensor],
    affine: tuple[torch.Tensor, torch.Tensor | None],
    geometry: ConvGeometry,
    *,
    rigorous: bool = False,
    endpoints: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return an NCHW interval from centre/radius, or rigorous original endpoints.

    Round-to-nearest FMAs give error at most gamma(k) times the exact positive
    magnitude sum e = |c|*|W| + r*|W| + |bias|, for k=C*KH*KW+1 and
    gamma(k)=ku/(1-ku). Use gamma/(1-gamma) to account for the computed e
    underestimating the exact sum, plus a floor for subnormal errors. Round
    the widening and final endpoints outwards. Overflow gives the whole line.
    """
    first, second = (value.contiguous() for value in inputs)
    weight, bias = affine
    weight = weight.contiguous()
    bias_arg = weight if bias is None else bias.contiguous()
    lower = _outputs(first, weight, geometry)
    upper = torch.empty_like(lower)
    shape = _shape_args(first, weight, lower, geometry)
    n, o, oh, ow = lower.shape
    if rigorous:
        info = torch.finfo(first.dtype)
        u = info.eps * 0.5
        k = weight[0].numel() + 1
        if k * u >= 0.25:
            return lower.fill_(-torch.inf), upper.fill_(torch.inf)
        factor = (k * u / (1 - 2 * k * u)) * (1 + 4 * u)
        _rounded_conv[(triton.cdiv(n * oh * ow, 16), triton.cdiv(o, 16))](
            first, second, weight, bias_arg, lower, upper, *shape, bias is not None, endpoints,
            factor, 4 * k * info.tiny, u, info.tiny, 16, 16,
            enable_fp_fusion=False,
        )
    else:
        _fast_conv[(triton.cdiv(n * oh * ow, 64), triton.cdiv(o, 32))](
            first, second, weight, bias_arg, lower, upper, *shape, bias is not None, False,
            64, 32, 32,
        )
    return lower, upper


def radius_conv(radius: torch.Tensor, weight: torch.Tensor, geometry: ConvGeometry) -> torch.Tensor:
    """Convolve NCHW nonnegative radii with the absolute weights, without a midpoint."""
    radius, weight = radius.contiguous(), weight.contiguous()
    spread = _outputs(radius, weight, geometry)
    n, o, oh, ow = spread.shape
    _fast_conv[(triton.cdiv(n * oh * ow, 64), triton.cdiv(o, 32))](
        radius, radius, weight, weight, spread, spread, *_shape_args(radius, weight, spread, geometry),
        False, True, 64, 32, 32,
    )
    return spread
