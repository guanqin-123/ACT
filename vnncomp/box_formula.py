"""Strict readers for structured VNN-LIB 2.0 proofs with a single vector box."""
from pathlib import Path
import re

import numpy as np


def endpoint(lines, wrapper, op, name, index=None):
    """Relax a bound outwards for both decimal and declared float32 semantics."""
    prefix = re.escape(f"({wrapper} ({op} {name}[0,")
    match = re.fullmatch(prefix + r"([0-9]+)\] (-?[0-9]+\.[0-9]+)\)\)", next(lines))
    if match is None or (index is not None and int(match[1]) != index):
        raise ValueError("unexpected assertion")
    value = float(match[2])
    if op not in ("<=", ">=") or not abs(value) < 100:
        raise ValueError("unsupported comparison")
    sign = np.inf if op == "<=" else -np.inf
    wide = np.nextafter(value, sign)
    single = float(np.nextafter(np.float32(value), np.float32(sign)))
    return int(match[1]), (max if op == "<=" else min)(wide, single)


def vector_box(path, n, m):
    """Return bounds and remaining assertions. The caller must exhaust them."""
    clean = (s.partition(";")[0].strip() for s in Path(path).read_text(encoding="ascii").splitlines())
    lines = iter(s for s in clean if s)
    for header in ("(vnnlib-version <2.0>)", "(declare-network N",
                   f"(declare-input  X float32 [1, {n}])", f"(declare-output Y float32 [1, {m}])", ")"):
        if next(lines) != header:
            raise ValueError("unsupported network declaration")
    hi, lo = zip(*[(endpoint(lines, "assert", "<=", "X", i)[1],
                    endpoint(lines, "assert", ">=", "X", i)[1]) for i in range(n)])
    if any(l > h for l, h in zip(lo, hi)):
        raise ValueError("inverted input box")
    return lo, hi, lines
