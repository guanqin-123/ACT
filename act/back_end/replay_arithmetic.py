"""Shared FP64 operators for replaying real-valued affine bounds.

Each caller supplies its own scale and reduction lengths. Graph traversal,
domain coverage and acceptance policies remain with their respective solvers.
"""
from math import inf

import torch
import torch.nn.functional as F

from act.back_end.core import Bounds


def _allowance(scale, length):
    """Guard sums by the sum of absolute products before cancellation.

    For FP64 multiply/add reductions with n terms the usual relative
    coefficient is gamma_(2n) = 2n*u/(1-2n*u), u = eps/2. Also allow
    for computing the scale itself, bias and joins. The additive term
    bounds underflow in the products and reductions. Overflow and
    nonfinite results invalidate the entire replay.
    """
    fp = torch.finfo(torch.float64)
    n = length + 8
    if n * fp.eps > .01:
        raise ValueError("reduction too wide for the FP64 guard")
    return (8 * n) * (fp.eps * scale + fp.tiny)


def _outward(lo, hi, error):
    return Bounds(torch.nextafter(lo - error, torch.full_like(lo, -inf)),
                  torch.nextafter(hi + error, torch.full_like(hi, inf)))


def _lower_trial(lo, error):
    """Use the central derivative while keeping each outward FP64 endpoint."""
    safe = torch.nextafter((lo - error).detach(), torch.full_like(lo, -inf))
    return safe + (lo - lo.detach()) if lo.requires_grad else safe


def residual_upper(lo, hi, slope):
    """Maximize ReLU(z) - slope*z for the actual stored slope, including rounding."""
    # 1 - slope and the subsequent product can both round down.
    up = torch.full_like(slope, inf)
    right = torch.nextafter(1. - slope, up) * hi
    return torch.nextafter(torch.maximum(-slope * lo, right), up)


def _direct_convolution(x):
    # Keep the dot-product error model on both devices. Transform-domain
    # convolution algorithms need a different rounding analysis.
    backend = torch.backends.cudnn if x.is_cuda else torch.backends.mkldnn
    return backend.flags(enabled=False)


def _conv_rows(a, weight, stride, padding=(0, 0), size=None):
    """Direct FP64 convolution adjoint for independent proof rows.

    A matrix product sums output channels, then fold adds overlapping taps.
    Neither operation changes basis, so each route remains a sum of the
    original products covered by account(). Folding all rows as disjoint
    channel groups avoids a separate CUDA col2im launch per objective.
    """
    n, channels, h, w = a.shape
    out, inputs, kh, kw = weight.shape
    if (a.dtype != torch.float64 or weight.dtype != torch.float64 or not n
            or channels != out):
        raise ValueError("expected FP64 convolution rows matching the weight")
    if size is None:
        size = ((h - 1) * stride[0] + kh - 2 * padding[0],
                (w - 1) * stride[1] + kw - 2 * padding[1])
    if ((size[0] + 2 * padding[0] - kh) // stride[0] + 1,
            (size[1] + 2 * padding[1] - kw) // stride[1] + 1) != (h, w):
        raise ValueError("inconsistent convolution adjoint size")
    # Keep the transient column buffer below 256 MiB unless a single
    # objective already needs more. The output and its adjoint stay dense.
    chunk = max(1, (32 << 20) // (inputs * kh * kw * h * w))
    matrix = weight.flatten(1).T

    def expand(rows):
        cols = torch.bmm(matrix.expand(len(rows), -1, -1), rows.flatten(2))
        if kh == kw == 1 and stride == (1, 1) and padding == (0, 0):
            return cols.reshape(len(rows), inputs, h, w)
        folded = F.fold(cols.flatten(0, 1), size, (kh, kw), padding=padding, stride=stride)
        return folded.reshape(len(rows), inputs, *size)

    if n <= chunk:
        return expand(a)
    return torch.cat([expand(rows) for rows in a.split(chunk)])
