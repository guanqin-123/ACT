"""Strict lowering for masked-mean regressors followed by a scalar Sigmoid."""
from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
import logging
from math import inf, isfinite
from pathlib import Path
import re
from time import monotonic

import numpy as np
import torch

from act.back_end.solver.masked_mean import dense_parameters, excludes
from act.front_end.vnnlib_loader.endpoints import outward, outward_endpoints
from vnncomp.witness_check import NUMBER
from vnncomp.graph_contract import Coefficients, identify
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)

# The original digests bypass structural parsing for large models. File
# size is only an index for the reference data. Bind all masks, reductions,
# layout and slice constants even when the learned parameters differ.
_GRAPHS = {
    413963: (1, "3e04feaf5860e23f7a2a6dd2ce1bf481dd99b579b76aa48659ab7b60cf175b4c"),
    627564: (2, "e1a0417d395694a3e7a234af1dac9d4fdcaee4962ff5583548ae30c8be456736"),
    100937498: (1, "efb7059381f569287f8c37ff30fb505205effce21fc22f5c8c4e3ef308365f30"),
    151478151: (2, "a86f4357cc2e07df6739d8242076ec71cbbe56aa8b0a0e4beed0323193663436"),
}
_LAYOUTS = {
    "189f0130d62bfa914e61a7e12732831af601d15cebb59f4d30f6540b678daa5a": _GRAPHS[413963][1],
    "300206d78d50b2d3a5e81a6231871ec8ec619214c25fb62728ba05bce2761d04": _GRAPHS[627564][1],
    "0ab070c3edf2e1a450409803f2a863bdefaae9fea04331a19797c9f7ef90c75c": _GRAPHS[100937498][1],
    "524ae4e97f886f048437f8d68e671455ef3c53b20c9d1ffc2c4cdbab657e0866": _GRAPHS[151478151][1],
}


def _layers(data, copies, device):
    import onnx

    model = onnx.load_model_from_string(data)
    params = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    names = [n.input[1] for n in model.graph.node if n.op_type == 'MatMul']
    if len(names) != 6 * copies or (copies == 2 and any(
            not np.array_equal(params[x], params[y]) for x, y in zip(names[:6], names[6:], strict=True))):
        raise ValueError("unexpected parallel weights")

    def tensor(key):
        return torch.tensor(params[key], dtype=torch.float64, device=device)

    def tower(i, name, start, end, width):
        def dense(j):
            return dense_parameters(tensor(names[2 * i + j]), tensor(f"{name}_mlp{j+1}.bias"))
        return slice(start, end), width, dense(0), dense(1)

    groups = [tower(0, "sample", 0, 3, 6), tower(1, "predicate", 3, 9, 13),
              tower(2, "join", 9, 11, 6)]
    layers = [dense_parameters(tensor(f"out_mlp{i}.weight").T, tensor(f"out_mlp{i}.bias"))
              for i in (1, 2)]
    return groups, layers


@lru_cache(maxsize=2)
def _branch(rows):
    # Consume an entire conjunction including coordinate order. Each output
    # condition must be paired with its original input box.
    number = f"({NUMBER.pattern})"
    atoms = [rf"\({sign} X\[0,{i},{j}\] {number}\)"
             for i in range(rows) for j in range(14) for sign in (">=", "<=")]
    return re.compile(r"\(and " + " ".join(atoms) + rf" \((<=|>=) Y\[0,0\] {number}\)\)")


def _literal(word):
    value = float(word)
    if len(word) > 128 or not isfinite(value):
        raise ValueError("invalid finite decimal")
    # The pooling masks and other binary coordinates are kept as points.
    # Never admit a decimal close enough to round to an exact bit.
    if value in (0., 1.) and word not in ("0.0", "1.0") and Decimal(word) != value:
        raise ValueError("inexact bit")
    return value


def _coordinates(words):
    """Reject inverted decimal pairs before either floating-point expansion."""
    values = list(map(_literal, words))
    for i in range(0, len(values), 2):
        lo, hi = values[i], values[i+1]
        # Binary64 conversion is monotone. Only distinct spellings that
        # round to the same value need an exact decimal comparison.
        if lo > hi or (lo == hi and words[i] != words[i+1]
                       and Decimal(words[i]) > Decimal(words[i+1])):
            raise ValueError("inverted input box")
    return values


def _batch_tensors(boxes, lower, limits, rows, device):
    values = np.asarray(boxes, dtype=np.float64).reshape(-1, rows, 14, 2)

    def expand(x, upper):
        widened = outward_endpoints(x, upper=upper)
        # _literal checked that every coordinate rounding to a bit is exact.
        # Changing a mask from a point into an interval invalidates pooling.
        bound = np.where((x == 0) | (x == 1), x, widened)
        return torch.from_numpy(bound).to(device)

    return (expand(values[..., 0], False), expand(values[..., 1], True),
            torch.tensor(lower, device=device, dtype=torch.bool),
            torch.tensor(limits, device=device, dtype=torch.float64))


def _lines(stream, deadline):
    # Even a dual conjunction with 617 maximal-length literals fits in 128 KiB.
    while line := stream.readline(128 * 1024 + 1):
        if len(line) > 128 * 1024:
            raise ValueError("oversized line")
        if monotonic() >= deadline:
            raise TimeoutError("cardinality parsing deadline")
        if line := line.strip():
            yield line


def _batches(spec, copies, device, deadline, batch_size):
    """Yield disjoint groups of complete conjunctions. Exhaustion validates EOF."""
    rows = 11 * copies
    expected = ["(vnnlib-version <2.0>)", "(declare-network N",
                f"(declare-input  X float32 [1, {rows}, 14])", "(declare-output Y float32 [1, 1])",
                ")", "(assert (or"]
    pattern = _branch(rows)
    with Path(spec).open(encoding="ascii") as stream:
        lines = _lines(stream, deadline)
        if any(next(lines, "") != item for item in expected):
            raise ValueError("unsupported declarations")
        boxes, lower, limits = [], [], []
        seen = False
        for line in lines:
            if line == "))":
                break
            match = pattern.fullmatch(line)
            if match is None:
                raise ValueError("unexpected branch")
            *values, op, limit = match.groups()
            boxes.append(_coordinates(values))
            lower.append(op == "<=")
            limits.append(outward(_literal(limit), lower[-1], adjacent=False))
            seen = True
            if len(boxes) == batch_size:
                yield _batch_tensors(boxes, lower, limits, rows, device)
                boxes, lower, limits = [], [], []
        else:
            raise ValueError("unterminated disjunction")
        if not seen or next(lines, None) is not None:
            raise ValueError("empty or extra assertions")
        if boxes:
            yield _batch_tensors(boxes, lower, limits, rows, device)


def _boxes(spec, copies, device):
    """Read a small complete property in one batch for direct inspection."""
    batch, = _batches(spec, copies, device, inf, 1024)
    return batch


def _prove_batch(batch, groups, layers, copies, deadline):
    """Retry narrower groups if the combined search exceeded the frontier limit."""
    if monotonic() >= deadline:
        return False
    lo, hi, lower, limits = batch
    if excludes(lo, hi, groups, layers, copies, lower, limits, deadline):
        return True
    if len(lo) == 1:
        return False
    half = len(lo) // 2
    return all(_prove_batch(tuple(t[part] for t in batch), groups, layers, copies, deadline)
               for part in (slice(None, half), slice(half, None)))


def prove_cardinality(onnx_path, spec_path, device, deadline):
    try:
        path = Path(onnx_path)
        if path.stat().st_size > 160 * 2**20 or monotonic() >= deadline:
            return False
        data = path.read_bytes()
        copies_by_digest = {digest: copies for copies, digest in _GRAPHS.values()}
        key = identify(data, method="prove_cardinality", references=copies_by_digest,
                       layouts=_LAYOUTS, policy=Coefficients.LEARNED)
        copies = copies_by_digest[key]
        if monotonic() >= deadline:
            return False
        groups, layers = _layers(data, copies, device)
        del data
        # Only the graph is known here. A streaming property must still reach EOF.
        attempt("prove_cardinality", "recognition", "recognized", "checked masked-mean towers")
        # Differences of two scores need substantially more subdivisions.
        # Leave room for the solver's bounded frontier in both cases.
        size = 256 if copies == 1 else 128
        count = 0
        for batch in _batches(spec_path, copies, device, deadline, size):
            if not _prove_batch(batch, groups, layers, copies, deadline):
                attempt("prove_cardinality", "coverage", "incomplete", "unresolved batch")
                log.info("[cardinality] unresolved batch after %d excluded branches", count)
                return False
            count += len(batch[0])
        # A full final batch is yielded before the closing delimiter is read.
        # Only reaching this point confirms that the complete property was read.
        attempt("prove_cardinality", "coverage", "complete", "all branches checked through EOF")
        result = count > 0 and monotonic() < deadline
        log.info("[cardinality] independent branches=%d excluded_all=%s", count, result)
        return result
    except (OSError, ValueError, RuntimeError, ArithmeticError, IndexError, KeyError, TypeError) as exc:
        attempt("prove_cardinality", "adapter", "failed", type(exc).__name__)
        log.info("[cardinality] no certificate (%s)", exc)
        return False
