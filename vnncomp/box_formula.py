"""Strict readers for structured VNN-LIB 2.0 proofs with a single vector box."""
from decimal import Decimal
from pathlib import Path
import re

from act.front_end.vnnlib_loader.endpoints import outward


def _expand(lows, highs, *, adjacent):
    # Ordered widened bounds cannot establish that the source box was
    # nonempty. Compare the original decimal endpoints first.
    if not len(lows) or any(a > b for a, b in zip(lows, highs, strict=True)):
        raise ValueError("empty input box")
    lo = tuple(outward(x, False, adjacent=adjacent) for x in lows)
    hi = tuple(outward(x, True, adjacent=adjacent) for x in highs)
    return lo, hi


def input_box(prop, *, limit=None):
    """Directed endpoints for a fully parsed, unconditional input box."""
    if limit is not None and any(abs(x) > limit for x in (*prop.lb, *prop.ub)):
        raise ValueError("unsupported input magnitude")
    return _expand(prop.lb, prop.ub, adjacent=False)


def _read_endpoint(lines, wrapper, op, name, index=None):
    prefix = re.escape(f"({wrapper} ({op} {name}[0,")
    match = re.fullmatch(prefix + r"([0-9]+)\] (-?[0-9]+\.[0-9]+)\)\)", next(lines))
    if match is None or (index is not None and int(match[1]) != index):
        raise ValueError("unexpected assertion")
    value = Decimal(match[2])
    if op not in ("<=", ">=") or not abs(float(value)) < 100:
        raise ValueError("unsupported comparison")
    return int(match[1]), value


def endpoint(lines, wrapper, op, name, index=None):
    """Relax a bound outwards for both decimal and declared float32 semantics."""
    i, value = _read_endpoint(lines, wrapper, op, name, index)
    return i, outward(value, op == "<=")


def vector_box(path, n, m):
    """Return bounds and remaining assertions. The caller must exhaust them."""
    clean = (s.partition(";")[0].strip() for s in Path(path).read_text(encoding="ascii").splitlines())
    lines = iter(s for s in clean if s)
    for header in ("(vnnlib-version <2.0>)", "(declare-network N",
                   f"(declare-input  X float32 [1, {n}])", f"(declare-output Y float32 [1, {m}])", ")"):
        if next(lines) != header:
            raise ValueError("unsupported network declaration")
    highs, lows = zip(*[(_read_endpoint(lines, "assert", "<=", "X", i)[1],
                         _read_endpoint(lines, "assert", ">=", "X", i)[1]) for i in range(n)])
    lo, hi = _expand(lows, highs, adjacent=True)
    return lo, hi, lines
