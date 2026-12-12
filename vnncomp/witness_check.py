# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Recheck a SAT witness file against the original VNNLIB 2.0 property before it is published.

The property is parsed again from the original file by this module's own reader,
independently of the specification objects that produced the counterexample, and
the witness input is read back from the file that is about to be published, so
the values checked are the serialized ones. The caller supplies the model to run.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

TOKEN = re.compile(r";[^\n]*|[()]|[^();\s]+")
VAR = re.compile(r"([XY])_(0|[1-9]\d*)")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
BOX_TOLERANCE = 1e-6
"""Largest excess of a witness input over the original box, as in the VNN-COMP witness audit."""

type Expr = str | tuple[Expr, ...]
type Row = tuple[tuple[tuple[int, float], ...], float, bool]
type Disjunct = frozenset[Row]
type Decl = tuple[str, str, tuple[int, ...]]


class PropertyError(ValueError):
    """Invalid or unsupported property or witness file."""


@dataclass(frozen=True, slots=True)
class Property:
    """Input box and unsafe output DNF (OR of ANDs of signed linear rows)."""

    lb: tuple[float, ...]
    ub: tuple[float, ...]
    unsafe: frozenset[Disjunct]


def forms(text: str) -> list[tuple[Expr, int, int]]:
    """Top-level s-expressions with their source spans."""
    stack: list[list[Expr]] = []
    parsed: list[tuple[Expr, int, int]] = []
    start = 0
    for token in TOKEN.finditer(text):
        value = token[0]
        if value.startswith(";"):
            continue
        if value == "(":
            if not stack:
                start = token.start()
            stack.append([])
        elif value == ")" and stack:
            expr = tuple(stack.pop())
            if stack:
                stack[-1].append(expr)
            else:
                parsed.append((expr, start, token.end()))
        elif stack:
            stack[-1].append(value)
        else:
            raise PropertyError(f"Unexpected token {value!r} at {token.start()}")
    if stack:
        raise PropertyError("Unclosed s-expression")
    return parsed


def _scalar(term: Expr, prefix: str) -> int | None:
    match = VAR.fullmatch(term) if isinstance(term, str) else None
    return int(match[2]) if match and match[1] == prefix else None


def _number(term: Expr) -> float:
    if isinstance(term, str) and NUMBER.fullmatch(term) and math.isfinite(float(term)):
        return float(term)
    raise PropertyError(f"Expected a finite numeric atom: {term!r}")


def _output_dnf(expr: Expr, width: int) -> frozenset[Disjunct]:
    if not isinstance(expr, tuple) or not expr:
        raise PropertyError(f"Invalid output assertion: {expr!r}")
    op, *args = expr
    if op == "or" and args:
        return frozenset().union(*(_output_dnf(arg, width) for arg in args))
    if op == "and" and args:
        return frozenset(frozenset().union(*branches) for branches in
                         itertools.product(*(_output_dnf(arg, width) for arg in args)))
    if op not in ("<=", ">=", "<", ">") or len(args) != 2:
        raise PropertyError(f"Unsupported output constraint: {expr!r}")
    if op in (">=", ">"):
        args.reverse()
    coeffs: dict[int, float] = {}
    rhs = 0.0
    for sign, arg in zip((1.0, -1.0), args, strict=True):
        index = _scalar(arg, "Y")
        if index is None:
            rhs -= sign * _number(arg)
        elif index < width:
            coeffs[index] = coeffs.get(index, 0.0) + sign
        else:
            raise PropertyError(f"Output coordinate out of range: {arg!r}")
    row = (tuple(sorted((i, v) for i, v in coeffs.items() if v)), rhs, op in ("<", ">"))
    if not row[0]:
        raise PropertyError(f"Expected a nonconstant output constraint: {expr!r}")
    return frozenset((frozenset((row,)),))


def _parse_flat(text: str, sizes: tuple[int, int]) -> Property:
    """Inclusive input box and unsafe formula over flat ``X_i`` / ``Y_j`` scalars."""
    nin, nout = sizes
    lb, ub = [-math.inf] * nin, [math.inf] * nin
    unsafe: frozenset[Disjunct] = frozenset((frozenset(),))
    for form, _, _ in forms(text):
        match form:
            case ("assert", ((">=" | "<=") as op, left, right)) if (
                _scalar(left, "X") is not None or _scalar(right, "X") is not None
            ):
                index = _scalar(left, "X")
                if index is None:
                    index = _scalar(right, "X")
                    left, right = right, left
                    op = ">=" if op == "<=" else "<="
                if index is None or index >= nin:
                    raise PropertyError(f"Input coordinate out of range: {left!r}")
                bound = _number(right)
                if op == ">=":
                    lb[index] = max(lb[index], bound)
                else:
                    ub[index] = min(ub[index], bound)
            case ("assert", body):
                unsafe = frozenset(a | b for a in unsafe for b in _output_dnf(body, nout))
            case _:
                raise PropertyError(f"Unsupported form: {form!r}")
    if any(not math.isfinite(a + b) or a > b for a, b in zip(lb, ub)):
        raise PropertyError("The input box is incomplete or empty")
    if not unsafe or not all(unsafe):
        raise PropertyError("Missing unsafe output disjuncts")
    return Property(tuple(lb), tuple(ub), unsafe)


def original_property(text: str, in_decl: Decl, out_decl: Decl) -> Property:
    """Read a single-network VNNLIB 2.0 property; tensor indices become flat scalars."""
    header = [(expr, end) for expr, _, end in forms(text)
              if isinstance(expr, tuple) and expr and expr[0] in ("vnnlib-version", "declare-network")]
    if not header or header[-1][0][0] != "declare-network":
        raise PropertyError("Expected a VNNLIB 2.0 network declaration")
    names = {in_decl[0]: ("X", in_decl[2]), out_decl[0]: ("Y", out_decl[2])}
    index = re.compile(rf"\b({'|'.join(map(re.escape, names))})\[([\d,\s]+)\]")

    def flatten(match: re.Match[str]) -> str:
        axis, dims = names[match[1]]
        coordinates = tuple(map(int, match[2].split(",")))
        if len(coordinates) != len(dims) or not all(0 <= c < d for c, d in zip(coordinates, dims)):
            raise PropertyError(f"Invalid index {match[0]}")
        flat = 0
        for coordinate, width in zip(coordinates, dims, strict=True):
            flat = flat * width + coordinate
        return f"{axis}_{flat}"

    body = index.sub(flatten, re.sub(r";[^\n]*", "", text[header[-1][1]:]))
    return _parse_flat(body, (math.prod(in_decl[2]), math.prod(out_decl[2])))


def witness_input(path: Path, in_decl: Decl, out_decl: Decl) -> list[float]:
    """The input values of a written ``sat`` witness; the claimed output is checked for form only."""
    lines = iter(line.strip() for line in path.read_text().splitlines() if line.strip())
    if next(lines, "") != "sat":
        raise PropertyError("The result file does not start with sat")
    values: list[list[float]] = []
    for name, dtype, shape in (in_decl, out_decl):
        dims = ",".join(str(int(d)) for d in shape)
        if next(lines, "") != f"{name} {dtype} [{dims}]":
            raise PropertyError(f"Invalid {name} header")
        block = [float(next(lines, "nan")) for _ in range(math.prod(shape))]
        if not all(map(math.isfinite, block)):
            raise PropertyError(f"Missing or non-finite {name} values")
        values.append(block)
    if next(lines, None) is not None:
        raise PropertyError("Extra data after the witness")
    return values[0]


def check_witness(path: Path, vnnlib: Path, in_decl: Decl, out_decl: Decl,
                  forward: Callable[[torch.Tensor], torch.Tensor]) -> tuple[bool, str]:
    """Whether the written witness lies in the original box and the model violates the property there.

    ``forward`` runs the original model on a float32 input of the declared shape;
    an unreadable property or witness is reported as invalid.
    """
    try:
        prop = original_property(vnnlib.read_text(), in_decl, out_decl)
        x = witness_input(path, in_decl, out_decl)
    except (PropertyError, OSError, ValueError) as error:
        return False, f"{type(error).__name__}: {error}"
    feed = torch.tensor(x, dtype=torch.float32)
    excess = max(0.0, *(max(lo - v, v - hi) for values in (x, feed.tolist())
                        for v, lo, hi in zip(values, prop.lb, prop.ub)))
    if excess > BOX_TOLERANCE:
        return False, f"box excess {excess:.9g} > {BOX_TOLERANCE:g}"
    y = forward(feed.reshape(in_decl[2])).detach().flatten().double().cpu().tolist()
    if len(y) < math.prod(out_decl[2]) or not all(map(math.isfinite, y)):
        return False, "model output too short or non-finite"
    best = -math.inf
    for conjunction in prop.unsafe:
        rows = [(rhs - math.fsum(c * y[j] for j, c in coeffs), strict) for coeffs, rhs, strict in conjunction]
        margin = min(m for m, _ in rows)
        best = max(best, margin)
        if all(m > 0 if strict else m >= 0 for m, strict in rows):
            return True, f"box excess={excess:.9g}; unsafe disjunct margin={margin:.9g}"
    return False, f"no unsafe disjunct holds; best margin={best:.9g}"


if __name__ == "__main__":
    import tempfile

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight = torch.tensor([[1.0, 0.0], [0.0, 2.0]], device=device)

    def model(x: torch.Tensor) -> torch.Tensor:
        return (x.to(device).reshape(1, 2) @ weight.T).reshape(1, 2)

    spec = ("(vnnlib-version <2.0>)\n(declare-network N\n  (declare-input X float32 [1, 2])\n"
            "  (declare-output Y float32 [1, 2]))\n"
            "(assert (<= X[0, 0] 1.0))\n(assert (>= X[0, 0] -1.0))\n"
            "(assert (<= X[0, 1] 1.0))\n(assert (>= X[0, 1] -1.0))\n"
            "(assert (or (and (>= Y[0, 1] Y[0, 0]) (>= Y[0, 1] 1.5)) (<= Y[0, 0] -2.0)))\n")
    decls: tuple[Decl, Decl] = (("X", "float32", (1, 2)), ("Y", "float32", (1, 2)))
    with tempfile.TemporaryDirectory(prefix="act-witness-") as directory:
        vnnlib = Path(directory, "p.vnnlib")
        vnnlib.write_text(spec)

        def witness(x: list[float], claimed_y: list[float]) -> Path:
            path = Path(directory, "w.txt")
            path.write_text("\n".join(["sat", "X float32 [1,2]", *map(str, x), "Y float32 [1,2]",
                                       *map(str, claimed_y)]) + "\n")
            return path

        cases = [
            ([0.0, 1.0], [0.0, 2.0], True),     # Y = (0, 2): first disjunct holds.
            ([0.5, 0.5], [0.5, 1.0], False),    # Y = (0.5, 1): neither disjunct holds.
            ([0.0, 1.5], [0.0, 3.0], False),    # Outside the box.
            ([0.5, 0.5], [0.0, 2.0], False),    # A false claimed Y does not count; the model decides.
        ]
        for x, claimed, expected in cases:
            valid, details = check_witness(witness(x, claimed), vnnlib, *decls, model)
            assert valid is expected, (x, details)
        Path(directory, "w.txt").write_text("sat\nX float32 [1,2]\n0.0\n")
        assert not check_witness(Path(directory, "w.txt"), vnnlib, *decls, model)[0]
    print(f"PASS witness_check ({device})")
