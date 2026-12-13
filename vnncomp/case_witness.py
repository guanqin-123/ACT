"""Restore single-model witnesses from integer-cast case rows."""

from collections.abc import Callable
from math import prod
from pathlib import Path

import torch

from vnncomp.witness_check import Decl


def prepare_case_witness(
    onnx: str | Path,
    decls: tuple[Decl, Decl],
    x: torch.Tensor,
    input_dim: int,
    raw_forward: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """Choose the input and evaluator for both export and serialized replay.

    IntegerInputCases.case_rows appends fixed subgraph values to each original
    input. The converted remainder consumes those values, while a VNN-LIB
    assignment carries only the original coordinates. Recompute the subgraph
    on the original ONNX every time, including after serialization.
    """
    shape = decls[0][2]
    width = prod(shape)
    if input_dim <= width:
        return x, raw_forward

    if tuple(x.shape) not in ((input_dim,), (1, input_dim)):
        raise ValueError(f"Expected one packed row of width {input_dim}, got {tuple(x.shape)}")

    from vnncomp.onnx_replay import original_forward

    original = x.detach().reshape(-1)[:width].reshape(shape).cpu()
    return original, original_forward(onnx, decls)
