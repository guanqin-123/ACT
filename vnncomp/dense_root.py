"""Check every disjunct of a union of input boxes and scalar output tests."""
from __future__ import annotations

import logging
from pathlib import Path
import re
from time import monotonic

import torch

from act.back_end.solver.dense_boxes import excludes
from act.front_end.vnnlib_loader.dense_chain import read_dense
from vnncomp.box_formula import outward
from vnncomp.run_evidence import attempt
from vnncomp.witness_check import NUMBER

log = logging.getLogger(__name__)
# Each box has a dense generator matrix at every layer. Bound the product
# before allocating a full batch for a wide graph.
_MAX_COEFFICIENTS = 1 << 20
_MAX_BATCH = 4096
_MAX_SPEC_BYTES = 32 << 20
_HEADER = re.compile(
    r"\s*\(vnnlib-version\s+(?:<2\.0>|2\.0)\)\s*\(declare-network\s+[A-Za-z_]\w*\s*"
    r"\(declare-input\s+X\s+float32\s+\[1,\s*(\d+)\]\)\s*"
    r"\(declare-output\s+Y\s+float32\s+\[1,\s*(\d+)\]\)\s*\)\s*"
    r"\(assert\s+\(or\s+")
_AND = re.compile(r"\(and\s+")
_TEST = re.compile(rf"\((>=|<=)\s+([XY])\[0,\s*(\d+)\]\s+({NUMBER.pattern})\)\s*")
_END = re.compile(r"\)\s*")
_EOF = re.compile(r"\)\s*\)\s*\Z")


def box_clauses(text, inputs, outputs, deadline):
    """Consume the entire formula sequentially, including the closing forms.

    Bounds and output tests may occur in any order inside a conjunction.
    Each assertion must be consumed and every coordinate bounded on both sides.
    """
    text = re.sub(r";[^\n]*", "", text)
    header = _HEADER.match(text)
    if header is None or tuple(map(int, header.groups())) != (inputs, outputs):
        raise ValueError("unsupported box union declarations")
    pos = header.end()
    while start := _AND.match(text, pos):
        if not monotonic() < deadline:
            raise TimeoutError("box union deadline")
        pos = start.end()
        lo, hi = [None] * inputs, [None] * inputs
        target = None
        while atom := _TEST.match(text, pos):
            pos = atom.end()
            op, name, index, word = atom.groups()
            index = int(index)
            if len(word) > 128:
                raise ValueError("oversized decimal")
            upper = op == "<="
            value = outward(word, upper, adjacent=False)
            if name == "Y":
                if index >= outputs or target is not None:
                    raise ValueError("expected one output test per box")
                target = index, upper, value
            else:
                row = hi if upper else lo
                if index >= inputs or row[index] is not None:
                    raise ValueError("invalid or repeated box coordinate")
                row[index] = value
        end = _END.match(text, pos)
        if not end or target is None or None in lo or None in hi:
            raise ValueError("incomplete input box or output clause")
        pos = end.end()
        yield lo, hi, *target
    if not _EOF.match(text, pos):
        raise ValueError("incomplete disjunction or extra assertions")


def _prove_batch(chain, clauses, device, deadline, capacity):
    def tensor(values, dtype):
        return torch.tensor(values, device=device, dtype=dtype)

    lo, hi, outputs, at_most, limits = zip(*clauses, strict=True)
    return excludes(chain.layers, tensor(lo, torch.float64), tensor(hi, torch.float64),
                    tensor(outputs, torch.long), tensor(at_most, torch.bool),
                    tensor(limits, torch.float64), deadline, max_boxes=capacity)


def prove_dense_boxes(model, spec, device, deadline):
    """Close the full union or leave the original property for ordinary BaB."""
    import onnx
    from google.protobuf.message import DecodeError
    try:
        if not monotonic() < deadline or Path(spec).stat().st_size > _MAX_SPEC_BYTES:
            return False
        chain = read_dense(model, device)
        width = max(chain.inputs, *(len(b) for _, b in chain.layers))
        capacity = _MAX_COEFFICIENTS // (width * chain.inputs)
        if capacity < 1:
            return False
        text = Path(spec).read_text(encoding="ascii")
        batch, count = [], 0
        for item in box_clauses(text, chain.inputs, chain.outputs, deadline):
            if not count:
                attempt("prove_dense_boxes", "recognition", "recognized", "dense chain and box union")
            count += 1
            batch.append(item)
            if len(batch) == min(_MAX_BATCH, capacity):
                if not _prove_batch(chain, batch, device, deadline, capacity):
                    attempt("prove_dense_boxes", "coverage", "incomplete", "unresolved batch")
                    return False
                batch.clear()
        if not count or (batch and not _prove_batch(chain, batch, device, deadline, capacity)):
            return False
        if not monotonic() < deadline:
            return False
        attempt("prove_dense_boxes", "coverage", "complete", f"{count} clauses checked through EOF")
        log.info("[dense-boxes] complete cover of %d clauses on %s", count, device)
        return True
    except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError,
            OSError, DecodeError, onnx.checker.ValidationError) as exc:
        attempt("prove_dense_boxes", "adapter", "failed", type(exc).__name__)
        log.info("[dense-boxes] unavailable (%s)", exc)
        return False
