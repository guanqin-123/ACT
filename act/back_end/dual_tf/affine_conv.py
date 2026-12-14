# ACT: Abstract Constraint Transformer. Licensed under AGPLv3+.
"""Signed FP64 spatial images for affine generators.

Only the center is computed here. The enclosing propagation caller must price
dot-product error using absolute weights and reject nonfinite results. Explicit
windows and ordinary matrix products preserve that rounding model even when
a backend would otherwise choose a transform-domain convolution.
"""
from collections.abc import Callable

import torch
import torch.nn.functional as F


# Includes the explicit patch matrix and a padded image and product tile.
# The persistent input, result, prepared kernel and BLAS workspace are separate.
_WORK_BYTES = 128 << 20


def _pair(value, minimum):
    if type(value) is int:
        value = (value, value)
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(i) is not int or i < minimum for i in value)):
        raise ValueError("invalid stride or padding")
    return tuple(value)


def prepare_conv(kind: str, weight: torch.Tensor, stride, pad) -> Callable[[torch.Tensor], torch.Tensor]:
    """Prepare one bias-free NCHW map with unit dilation and one group.

    The PyTorch weight order is OIHW for conv and IOHW for transpose. The
    transposed map requires zero output padding and full stride phases.
    """
    if kind not in ("conv", "transpose"):
        raise ValueError("expected conv or transpose")
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 4 or min(weight.shape) < 1
            or weight.dtype not in (torch.float32, torch.float64)
            or weight.layout != torch.strided or weight.device.type not in ("cpu", "cuda")):
        raise ValueError("expected a dense FP32 or FP64 convolution weight")
    sh, sw = _pair(stride, 1)
    ph, pw = _pair(pad, 0)
    a, b, kh, kw = weight.shape
    if kind == "conv":
        cout, cin = a, b
        sy, sx, py, px = sh, sw, ph, pw
        ry, rx = 1, 1
        cy, cx = 0, 0
        filters = weight
    else:
        if kh % sh or kw % sw:
            raise ValueError("transpose kernel must be divisible by stride")
        cin, cout = a, b
        # Output phase (iy, ix) receives taps (iy+dy*sh, ix+dx*sw)
        # at source offset (-dy, -dx). Reversing the coarse tap indices
        # gives a full cross-correlation with no inserted zero samples.
        ry, rx = sh, sw
        kh, kw = kh // ry, kw // rx
        sy, sx, py, px = 1, 1, kh - 1, kw - 1
        cy, cx = ph, pw
        filters = (weight.reshape(cin, cout, kh, ry, kw, rx)
                   .permute(1, 3, 5, 0, 2, 4).flip(-2, -1))
    taps = cin * kh * kw
    matrix = filters.double().contiguous().view(cout * ry * rx, taps).T

    def apply(x: torch.Tensor) -> torch.Tensor:
        if (not isinstance(x, torch.Tensor) or x.ndim != 4 or x.size(1) != cin
                or min(x.shape[-2:]) < 1 or x.dtype != torch.float64
                or x.layout != torch.strided or x.device != matrix.device):
            raise ValueError("expected FP64 NCHW input with matching channels and device")
        n, _, h, w = x.shape
        hp, wp = h + 2 * py, w + 2 * px
        rows, cols = (hp - kh) // sy + 1, (wp - kw) // sx + 1
        oh, ow = rows * ry - 2 * cy, cols * rx - 2 * cx
        if min(oh, ow) <= 0:
            raise ValueError("nonpositive convolution output dimensions")
        elements = cin * hp * wp + rows * cols * (taps + cout * ry * rx)
        chunk = max(1, _WORK_BYTES // (8 * elements))
        result = x.new_empty((n, cout, oh, ow))
        for start in range(0, n, chunk):
            tile = x[start:start + chunk]
            if py or px:
                tile = F.pad(tile, (px, px, py, py))
            # Tensor.unfold is a view. Pack all spatial locations and
            # generator rows in the chunk into one contiguous GEMM input.
            patches = tile.unfold(2, kh, sy).unfold(3, kw, sx)
            image = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, taps) @ matrix
            phases = image.view(len(tile), rows, cols, cout, ry, rx).permute(0, 3, 1, 4, 2, 5)
            target = result[start:start + chunk]
            if cy or cx:
                full = phases.reshape(len(tile), cout, rows * ry, cols * rx)
                target.copy_(full[:, :, cy:cy + oh, cx:cx + ow])
            else:
                # Phase shuffle writes directly into the final NCHW buffer.
                target.view_as(phases).copy_(phases)
        return result

    return apply
