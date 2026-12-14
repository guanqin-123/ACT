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

import operator
from decimal import Decimal
from fractions import Fraction
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

TOKEN = re.compile(r";[^\n]*|[()]|[^();\s]+")
VAR = re.compile(r"([XY])_(0|[1-9]\d*)")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
type Expr = str | tuple[Expr, ...]
type Decl = tuple[str, str, tuple[int, ...]]


class PropertyError(ValueError):
    """Invalid or unsupported property or witness file."""


@dataclass(frozen=True, slots=True)
class Property:
    """Exact input box and all remaining assertions, preserving Boolean structure."""

    lb: tuple[Decimal, ...]
    ub: tuple[Decimal, ...]
    assertions: tuple[Expr, ...]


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


def _number(term: Expr) -> Decimal:
    if isinstance(term, str) and NUMBER.fullmatch(term) and math.isfinite(float(term)):
        return Decimal(term)
    raise PropertyError(f"Expected a finite numeric atom: {term!r}")


def _parse_flat(text: str, width: int) -> Property:
    """Only unconditional coordinate bounds may tighten the candidate box."""
    lb, ub = [Decimal("-Infinity")] * width, [Decimal("Infinity")] * width
    remaining = []

    def add(term):
        if isinstance(term, tuple) and len(term) > 1 and term[0] == "and":
            for child in term[1:]:
                add(child)
            return
        if isinstance(term, tuple) and len(term) == 3 and term[0] in (">=", "<=", "=", "=="):
            op, left, right = term
            if _scalar(right, "X") is not None:
                left, right = right, left
                op = {">=": "<=", "<=": ">="}.get(op, op)
            index = _scalar(left, "X")
            if index is not None and isinstance(right, str) and NUMBER.fullmatch(right):
                if index >= width:
                    raise PropertyError("Input coordinate out of range")
                value = _number(right)
                if op != "<=":
                    lb[index] = max(lb[index], value)
                if op != ">=":
                    ub[index] = min(ub[index], value)
                return
        remaining.append(term)

    for form, _, _ in forms(text):
        if len(form) != 2 or form[0] != "assert":
            raise PropertyError(f"Unsupported form: {form!r}")
        add(form[1])
    if any(not a.is_finite() or not b.is_finite() or a > b for a, b in zip(lb, ub)):
        raise PropertyError("The input box is incomplete or empty")
    if not remaining:
        raise PropertyError("Missing unsafe output assertion")
    return Property(tuple(lb), tuple(ub), tuple(remaining))


def original_property(text: str, in_decl: Decl, out_decl: Decl) -> Property:
    """Read one declared VNNLIB 2.0 network. Reject any unsupported syntax."""
    text = re.sub(r";[^\n]*", "", text)
    # Normalize spaces within declarations and indices before tokenization.
    text = re.sub(r"\[\s*(?:\d+(?:\s*,\s*\d+)*)?\s*\]", lambda m: "".join(m[0].split()), text)
    header = forms(text)[:2]
    if len(header) != 2 or header[0][0] not in (("vnnlib-version", "<2.0>"), ("vnnlib-version", "2.0")):
        raise PropertyError("Expected VNNLIB 2.0 header")
    network, _, end = header[1]
    if (len(network) != 4 or network[0] != "declare-network" or not isinstance(network[1], str)
            or in_decl[0] == out_decl[0]):
        raise PropertyError("Expected a single input and output")
    for kind, decl, item in zip(("input", "output"), (in_decl, out_decl), network[2:], strict=True):
        name, dtype, shape = decl
        dims = "[" + ",".join(map(str, shape)) + "]"
        if item != ("declare-" + kind, name, dtype, dims) or any(d <= 0 for d in shape):
            raise PropertyError(f"{kind} declaration mismatch")
    names = {in_decl[0]: ("X", in_decl[2]), out_decl[0]: ("Y", out_decl[2])}
    index = re.compile(rf"\b({'|'.join(map(re.escape, names))})\[([\d,]*)\]")

    def flatten(match: re.Match[str]) -> str:
        axis, dims = names[match[1]]
        coordinates = tuple(map(int, match[2].split(","))) if match[2] else ()
        if len(coordinates) != len(dims) or not all(0 <= c < d for c, d in zip(coordinates, dims)):
            raise PropertyError(f"Invalid index {match[0]}")
        flat = 0
        for coordinate, width in zip(coordinates, dims, strict=True):
            flat = flat * width + coordinate
        return f"{axis}_{flat}"

    if re.search(r"\b[XY]_\d+\b", text[end:]):
        raise PropertyError("Legacy coordinates in VNNLIB 2.0")
    return _parse_flat(index.sub(flatten, text[end:]), math.prod(in_decl[2]))


def _satisfies(assertions, inputs, outputs):
    """Evaluate the supported scalar fragment exactly, including mixed X/Y polynomials."""
    operators = {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge,
                 "=": operator.eq, "==": operator.eq, "!=": operator.ne}
    saw_output = False

    def evaluate(term):
        nonlocal saw_output
        if isinstance(term, str):
            match = VAR.fullmatch(term)
            if not match:
                return Fraction(_number(term))
            is_output = match[1] == "Y"
            saw_output |= is_output
            return Fraction((outputs if is_output else inputs)[int(match[2])])
        if not term or not isinstance(term[0], str):
            raise PropertyError("Malformed expression")
        op = term[0]
        # Evaluate all operands even under OR. An unsupported branch must fail closed.
        args = [evaluate(child) for child in term[1:]]
        if args and all(type(a) is bool for a in args):
            if op == "or":
                return any(args)
            if op == "and":
                return all(args)
            if op == "not" and len(args) == 1:
                return not args[0]
        if args and all(isinstance(a, Fraction) for a in args):
            if op in operators and len(args) == 2:
                return operators[op](*args)
            if op == "+":
                return sum(args, Fraction())
            if op == "*":
                return math.prod(args)
            if op == "-":
                return -args[0] if len(args) == 1 else args[0] - sum(args[1:])
        raise PropertyError(f"Unsupported operator or operands: {op}")

    truth = [evaluate(term) for term in assertions]
    if not saw_output or not all(type(v) is bool for v in truth):
        raise PropertyError("Expected Boolean assertions with an output reference")
    return all(truth)


def _assignment(path, in_decl, out_decl):
    lines = iter(line.strip() for line in path.read_text().splitlines() if line.strip())
    if next(lines, "") != "sat":
        raise PropertyError("The result file does not start with sat")
    blocks = []
    for name, dtype, shape in (in_decl, out_decl):
        dims = ",".join(str(int(d)) for d in shape)
        if next(lines, "") != f"{name} {dtype} [{dims}]":
            raise PropertyError(f"Invalid {name} header")
        blocks.append([_number(next(lines, "")) for _ in range(math.prod(shape))])
    if next(lines, None) is not None:
        raise PropertyError("Extra data after the witness")
    return blocks


def witness_input(path: Path, in_decl: Decl, out_decl: Decl) -> list[float]:
    return list(map(float, _assignment(path, in_decl, out_decl)[0]))


def check_witness(path: Path, vnnlib: Path, in_decl: Decl, out_decl: Decl,
                  forward: Callable[[torch.Tensor], torch.Tensor], *,
                  box_tolerance: float = 0., require_output_match=False, prop=None) -> tuple[bool, str]:
    """Re-evaluate serialized decimals and float32 inputs against all original assertions."""
    if box_tolerance != 0:
        raise ValueError("Only exact input-box checks are supported")
    try:
        prop = prop or original_property(vnnlib.read_text(), in_decl, out_decl)
        x, claimed = _assignment(path, in_decl, out_decl)
        feed = torch.tensor(list(map(float, x)), dtype=torch.float32, device="cpu")
        actual = feed.tolist()
        for i, (lo, hi, raw, cast) in enumerate(zip(prop.lb, prop.ub, x, actual, strict=True)):
            if not (lo <= raw <= hi and lo <= cast <= hi):
                return False, f"box excess at coordinate {i}"
        y = forward(feed.reshape(in_decl[2])).detach().flatten().double().cpu().tolist()
        if len(y) < len(claimed) or not all(map(math.isfinite, y)):
            return False, "model output too short or non-finite"
        # Lifted verification terms may follow the original model outputs.
        if require_output_match and claimed != [Decimal.from_float(v) for v in y]:
            return False, "serialized output does not match ONNX replay"
        if not _satisfies(prop.assertions, x, claimed):
            return False, "serialized assignment violates original assertions"
        y = y[:len(claimed)]
        if not _satisfies(prop.assertions, actual, y) or (
                actual != x and not _satisfies(prop.assertions, x, y)):
            return False, "original assertions do not all hold"
        return True, "all original assertions hold on serialized and float32 inputs"
    except (PropertyError, OSError, ValueError, ArithmeticError, IndexError) as error:
        return False, f"{type(error).__name__}: {error}"


def _check_concat() -> None:
    """Both ONNX axis spellings must preserve repeated operands in each lane."""
    from onnx import helper, TensorProto
    from onnx2torch import convert
    from act.back_end.core import Bounds
    from act.back_end.interval_tf.tf_mlp import tf_concat, tf_transpose
    from act.pipeline.verification.torch2act import build_act

    x = torch.tensor([1., 2.], dtype=torch.float32, device="cpu").reshape(1, 1, 1, 2, 1)
    for axis in (4, -1):
        graph = helper.make_graph(
            [helper.make_node("Concat", ["X", "X"], ["Y"], axis=axis)], "concat",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, list(x.shape))],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 1, 2, 2])])
        model = convert(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]))
        layers, preds, _ = build_act(model, tuple(x.shape))
        expected = model(x).flatten(1)
        assert expected.tolist() == [[1., 1., 2., 2.]]
        for sample in (x, x.flatten(1)):
            boxes = {}
            for layer in layers:
                parts = [boxes[p] for p in preds[layer.id]] or [Bounds(sample, sample)]
                if layer.kind == "TRANSPOSE":
                    fact = tf_transpose(layer, parts[0])
                else:
                    assert layer.kind == "CONCAT" and len(parts) == 2
                    fact = tf_concat(layer, parts)
                boxes[layer.id] = fact.bounds
            box = boxes[layers[-1].id]
            assert torch.equal(box.lb.flatten(1), expected) and torch.equal(box.ub.flatten(1), expected)


def _check_real_box(path: Path) -> None:
    """Proof endpoints enclose the decimals. Witness endpoints lie inside."""
    from act.front_end.vnnlib_loader.dense_box import dense_box
    from act.front_end.vnnlib_loader.vnnlib_parser import parse_vnnlib_2_0
    from vnncomp.dense_witness import _interval

    width = 22_000
    text = (f"(vnnlib-version <2.0>)\n(declare-network N\n(declare-input X real [1,{width}])\n"
            "(declare-output Y real [1,1])\n)\n"
            + "".join(f"(assert (and (>= X[0,{i}] 0.1) (<= X[0,{i}] 0.7)))\n" for i in range(width))
            + "(assert (<= Y[0,0] 0.7))\n")
    assert dense_box(text) is not None
    path.write_text(text)
    previous = torch.get_default_dtype()
    try:
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)
            (box, output), = parse_vnnlib_2_0(path)
            assert Decimal.from_float(box.lb.max().item()) <= Decimal("0.1")
            assert Decimal.from_float(box.ub.min().item()) >= Decimal("0.7")
            assert Decimal.from_float(output.d.item()) >= Decimal("0.7")
    finally:
        torch.set_default_dtype(previous)
    lo, hi = _interval("0.1", "0.7")
    assert Decimal("0.1") <= float(lo) <= float(hi) <= Decimal("0.7")


def _check_stale_result(path: Path) -> None:
    """Exercise the real CLI preamble without importing a model or arming a signal."""
    import sys
    from unittest.mock import patch
    from vnncomp import act_run_instance as runner

    for budget in ("120", "0.01"):
        path.write_text("unsat\n")
        argv = ["runner", "unused.onnx", "unused.vnnlib", str(path), budget, "--device", "cpu"]
        observed = []
        with (patch.object(sys, "argv", argv), patch.object(sys, "stderr"),
              patch.object(runner, "run_vnncomp_instance", lambda args: observed.append(path.read_text()))):
            try:
                status = runner.main()
            except SystemExit as exc:
                status = exc.code
        if budget == "120":
            assert status == 2 and not observed
        else:
            assert status == 0 and observed == ["unknown\n"]
        assert path.read_text() == "unknown\n"
        runner._publish(path, "unsat", deadline=0.)
        assert path.read_text() == "unknown\n"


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

        def witness(x: list[float], claimed_y: list[float | Decimal]) -> Path:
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
        # The claimed value differs as a decimal, but rounds to exactly 2 in binary64.
        forged = witness([0., 1.], [0., Decimal("2.00000000000000000001")])
        assert not check_witness(forged, vnnlib, *decls, model, require_output_match=True)[0]
        assert check_witness(witness([0., 1.], [0., 2.]), vnnlib, *decls, model,
                             require_output_match=True)[0]
        Path(directory, "w.txt").write_text("sat\nX float32 [1,2]\n0.0\n")
        assert not check_witness(Path(directory, "w.txt"), vnnlib, *decls, model)[0]
        _check_real_box(vnnlib)
        _check_concat()
        _check_stale_result(Path(directory, "result"))
    print(f"PASS witness_check ({device})")
