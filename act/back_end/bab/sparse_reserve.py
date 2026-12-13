"""Lossless CSR products for the ordered FP64 residual reserve.

For the full matrix M = template.matrix[1:], the reserve at depth d is
M[d:, d:]. Pad the contracted dimension with d zeros and discard the first
d outputs. This keeps both CSR orientations immutable throughout the search.
Only exact zeros are omitted. No dot product has more nonzero summands than
its dense suffix, so replay_prices.step's FP64 summation allowances apply
unchanged. The summation order can differ from dense GEMM.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def _compile(matrix):
    """Share one CSR sparsity pattern between signed and absolute products."""
    csr = matrix.to_sparse_csr()
    if max(*csr.shape, csr._nnz()) > torch.iinfo(torch.int32).max:
        raise ValueError("reserve exceeds int32 CSR indexing")
    rows = csr.crow_indices().int()
    columns = csr.col_indices().int()
    values = csr.values()

    def packed(v):
        return torch.sparse_csr_tensor(rows, columns, v, size=matrix.shape,
                                       dtype=v.dtype, device=v.device)

    return packed(values), packed(values.abs())


@dataclass(frozen=True)
class _Products:
    depth: int
    left: tuple[torch.Tensor, torch.Tensor]
    right: tuple[torch.Tensor, torch.Tensor]

    def _apply(self, x, csr):
        d = self.depth
        if (x.ndim != 2 or x.shape[1] != csr.shape[1] - d or x.layout != torch.strided
                or x.dtype != torch.float64 or x.device != csr.device):
            raise ValueError("expected a matching [lanes, suffix] FP64 operand")
        width = csr.shape[0] - d
        if not len(x) or not width or not x.shape[1]:
            return x.new_zeros((len(x), width))
        # Both operands passed to sparse.mm have their native orientation.
        # In particular, no CSC or transposed sparse kernel is required.
        rhs = torch.nn.functional.pad(x.T, (0, 0, d, 0)) if d else x.T.contiguous()
        # The explicit sum reduction selects the CPU row-parallel CSR
        # kernel. CUDA accepts the ordinary sparse.mm overload.
        product = (torch.sparse.mm(csr, rhs, reduce="sum") if x.device.type == "cpu"
                   else torch.sparse.mm(csr, rhs))
        out = product[d:].T
        # A structural zero could hide an invalid multiplier in sparse
        # arithmetic. Prevent such lanes from supplying a finite bound.
        return out.masked_fill(~x.isfinite().all(1, keepdim=True), torch.nan)

    def forward(self, x, absolute=False):
        """Return x @ M[d:, d:] or its entrywise absolute-matrix variant."""
        return self._apply(x, self.right[int(absolute)])

    def reverse(self, x, absolute=False):
        """Return x @ M[d:, d:].T or its entrywise absolute-matrix variant."""
        return self._apply(x, self.left[int(absolute)])


class SparseReserve:
    """Compile once after ranking, then bind only matching complete reserves."""

    @torch.no_grad()
    def __init__(self, template):
        self.matrix = template.matrix[1:]
        self.absolute = template.absolute[1:]
        if (self.matrix.ndim != 2 or self.matrix.dtype != torch.float64
                or self.matrix.shape[0] > self.matrix.shape[1]):
            raise ValueError("expected an ordered FP64 reserve template")
        self.left = _compile(self.matrix)
        # Transpose the dense view before conversion. Transposing a CSR
        # tensor itself would produce CSC on some PyTorch builds.
        self.right = _compile(self.matrix.transpose(0, 1))

    def at(self, depth, reserve):
        """Reject truncated, reordered or unrelated rows before using the cache."""
        if (not 0 <= depth <= self.matrix.shape[0]
                or not self.matrix[depth:, depth:].is_set_to(reserve.matrix)
                or not self.absolute[depth:, depth:].is_set_to(reserve.absolute)):
            raise ValueError("reserve must be a complete view of the same template at this depth")
        return _Products(depth, self.left, self.right)
