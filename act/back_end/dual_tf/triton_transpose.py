# ACT: Abstract Constraint Transformer. Licensed under AGPLv3+.
"""Direct binary64 interval ConvTranspose2d with separate magnitude sums.

Each tile covers one residue class of the output coordinates modulo stride.
The kernel visits only taps that overlap the class. For example, stride two
with a 4x4 kernel has four taps per input channel at any interior output.
Unordered affine columns use the same sign selection as the endpoint pass.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_pair(
    Lo, Hi, Weight, L, U, MagL, MagU, N,
    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr, O: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, BM: tl.constexpr, BO: tl.constexpr,
):
    R: tl.constexpr = K // S
    Y: tl.constexpr = H + R - 1
    X: tl.constexpr = W + R - 1
    phase = tl.program_id(2)
    sy, sx = phase // S, phase % S
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    oc = tl.program_id(1) * BO + tl.arange(0, BO)
    b, y, x = m // (Y * X), (m // X) % Y, m % X
    lower = tl.full((BM, BO), 0, tl.float64)
    upper = tl.full((BM, BO), 0, tl.float64)
    mag_l = tl.full((BM, BO), 0, tl.float64)
    mag_u = tl.full((BM, BO), 0, tl.float64)
    for j in range(C * R * R):
        ci, dy, dx = j // (R * R), (j // R) % R, j % R
        iy, ix = y - dy, x - dx
        valid = (b < N) & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
        src = ((b * C + ci) * H + iy) * W + ix
        tap = ((ci * O + oc) * K + sy + S * dy) * K + sx + S * dx
        a = tl.load(Lo + src, valid, 0.)
        z = tl.load(Hi + src, valid, 0.)
        w = tl.load(Weight + tap, oc < O, 0.)
        # Never order a pair by value. The two symbolic tracks can cross.
        v = tl.broadcast_to(w[None, :], (BM, BO))
        p = tl.where(v >= 0., a[:, None], z[:, None])
        q = tl.where(v >= 0., z[:, None], a[:, None])
        lower = tl.fma(p, v, lower)
        upper = tl.fma(q, v, upper)
        mag_l = tl.fma(tl.abs(p), tl.abs(v), mag_l)
        mag_u = tl.fma(tl.abs(q), tl.abs(v), mag_u)
    spatial = (y * S + sy) * (X * S) + x * S + sx
    dest = (b[:, None] * O + oc[None, :]) * (Y * X * S * S) + spatial[:, None]
    mask = (b[:, None] < N) & (oc[None, :] < O)
    tl.store(L + dest, lower, mask)
    tl.store(U + dest, upper, mask)
    tl.store(MagL + dest, mag_l, mask)
    tl.store(MagU + dest, mag_u, mask)


def transpose_sums(lo, hi, weight, stride):
    """Four FP64 sums. Bias and reduction_error stay with spatial_pair."""
    n, c, h, w = lo.shape
    _, o, k, _ = weight.shape
    oh, ow = (h - 1) * stride + k, (w - 1) * stride + k
    bm, bo = (128, 1) if o == 1 else (32, 16)
    # Leave space for masked lanes at the end of each tile in signed i32
    # index arithmetic. Always defer large tensors to the reference pass.
    if max((n + bm) * c * h * w, c * (o + bo) * k * k,
           (n + bm) * (o + bo) * oh * ow) >= 2**31 or o > 65535 * bo:
        return None
    grid = (triton.cdiv(n * (oh // stride) * (ow // stride), bm), triton.cdiv(o, bo), stride**2)
    with torch.cuda.device(lo.device):
        outputs = tuple(lo.new_empty((n, o, oh, ow)) for _ in range(4))
        _transpose_pair[grid](lo.contiguous(), hi.contiguous(), weight.contiguous(),
                              *outputs, n, c, h, w, o, k, stride, bm, bo,
                              enable_fp_fusion=False, num_warps=4)
    return outputs


@triton.jit
def _transpose_adjoint(
    V, Weight, Coeff, Magnitude, N,
    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr, O: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, WITH_MAG: tl.constexpr,
    BM: tl.constexpr, BC: tl.constexpr,
):
    # A transposed convolution scatters x[n,c,h,w] into an unflipped
    # K x K window at (S*h, S*w). Its adjoint gathers that same window.
    OH: tl.constexpr = (H - 1) * S + K
    OW: tl.constexpr = (W - 1) * S + K
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    ci = tl.program_id(1) * BC + tl.arange(0, BC)
    b, y, x = m // (H * W), (m // W) % H, m % W
    src = b * (O * OH * OW) + (y * OW + x) * S
    coeff = tl.full((BM, BC), 0., tl.float64)
    if WITH_MAG:
        mag = tl.full((BM, BC), 0., tl.float64)
    for j in range(O * K * K):
        offset = (j // (K * K)) * (OH * OW) + ((j // K) % K) * OW + j % K
        v = tl.load(V + src + offset, b < N, 0.)
        w = tl.load(Weight + ci * (O * K * K) + j, ci < C, 0.)
        a = tl.broadcast_to(v[:, None], (BM, BC))
        p = tl.broadcast_to(w[None, :], (BM, BC))
        coeff = tl.fma(a, p, coeff)
        if WITH_MAG:
            mag = tl.fma(tl.abs(a), tl.abs(p), mag)
    dst = ((b[:, None] * C + ci[None, :]) * H + y[:, None]) * W + x[:, None]
    mask = (b[:, None] < N) & (ci[None, :] < C)
    tl.store(Coeff + dst, coeff, mask)
    if WITH_MAG:
        tl.store(Magnitude + dst, mag, mask)


def transpose_adjoint(v, weight, stride, with_magnitude):
    """FP64 adjoint for validated full windows.

    Exactly O*K*K FMAs per scalar, also for the optional magnitude sum.
    spatial_adjoint retains the same per-dot error budget and bias sign.
    Independent root replay charges its own error using the unsigned image.
    """
    n, o, oh, ow = v.shape
    c, _, k, _ = weight.shape
    h, w = (oh - k) // stride + 1, (ow - k) // stride + 1
    bm, bc = (16 if h * w < 64 else 32), 16
    # Include the final masked rows in the signed i32 addressing bound.
    if max((n + bm) * o * oh * ow, (c + bc) * o * k * k,
           (n + bm) * (c + bc) * h * w) >= 2**31 or c > 65535 * bc:
        return None
    grid = (triton.cdiv(n * h * w, bm), triton.cdiv(c, bc))
    with torch.cuda.device(v.device):
        coeff = v.new_empty((n, c, h, w))
        magnitude = torch.empty_like(coeff) if with_magnitude else None
        _transpose_adjoint[grid](
            v.contiguous(), weight.contiguous(), coeff, magnitude if with_magnitude else coeff,
            n, c, h, w, o, k, stride, with_magnitude, bm, bc,
            enable_fp_fusion=False, num_warps=bm // 8)
    return coeff, magnitude
