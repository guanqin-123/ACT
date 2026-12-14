"""Require a full TOP1 violation disjunction and an uninterrupted dense chain."""
from __future__ import annotations

import logging
from pathlib import Path
from time import monotonic

import torch

from act.back_end.interval_arithmetic import Ball
from act.back_end.solver.split_cover import prove_margin
from act.front_end.vnnlib_loader.dense_chain import read_dense
from act.front_end.vnnlib_loader.vnnlib_parser import extract_vnnlib_2_io_decls
from vnncomp.box_formula import outward
from vnncomp.run_evidence import attempt
from vnncomp.witness_check import original_property

log = logging.getLogger(__name__)


def _property(spec, n, classes):
    """Validate every rival, regardless of comparison direction or clause order."""
    if not 2 <= classes <= 128:
        raise ValueError("unsupported class count")
    decls = extract_vnnlib_2_io_decls(spec)
    if (decls is None or decls[0][1:] != ("float32", (1, n))
            or decls[1][1:] != ("float32", (1, classes))):
        raise ValueError("expected single-example float32 classifier declarations")
    prop = original_property(Path(spec).read_text(), *decls)
    (term,) = prop.assertions
    clauses = term[1:] if term and term[0] == "or" else (term,)
    scores = {f"Y_{i}": i for i in range(classes)}
    pairs = []
    for clause in clauses:
        wrapped = isinstance(clause, tuple) and len(clause) == 2 and clause[0] == "and"
        test = clause[1] if wrapped else clause
        if not isinstance(test, tuple) or len(test) != 3:
            raise ValueError("invalid output comparison")
        op, lhs, rhs = test
        if op not in (">=", "<=") or lhs not in scores or rhs not in scores:
            raise ValueError("expected score comparison")
        pairs.append((scores[lhs], scores[rhs]) if op == ">=" else (scores[rhs], scores[lhs]))
    if len(pairs) != classes - 1:
        raise ValueError("incomplete TOP1 property")
    target = pairs[0][1]
    if sorted(pairs) != [(j, target) for j in range(classes) if j != target]:
        raise ValueError("inconsistent rivals")
    return prop, target, decls


def _proof_box(prop, device):
    lo, hi = (torch.tensor([outward(x, upper) for x in values], dtype=torch.float64, device=device)
              for upper, values in ((False, prop.lb), (True, prop.ub)))
    return Ball.endpoints(lo, hi)


def _query(spec, n, classes, device):
    prop, target, _ = _property(spec, n, classes)
    return _proof_box(prop, device), target


def _vertex(chain, prop, target, model, decls, deadline):
    """Propose a vertex before the phase cover can consume the whole budget."""
    from act.back_end.solver.activation_vertices import piece_vertices
    from vnncomp.onnx_replay import original_forward, representable_box

    # The inward rounding belongs only to witness generation. The cover
    # still uses the full outward-rounded box, even for an empty float grid.
    lo, hi = representable_box(prop)
    weight, bias = chain.layers[-1]
    lo, hi = (v[None].to(weight) for v in (lo, hi))

    def logits(x):
        for w, b in chain.layers[:-1]:
            x = torch.nn.functional.linear(x, w, b).relu()
        return torch.nn.functional.linear(x, weight, bias)

    # Two evaluations cover the center and the first set of phase vertices.
    # A binary64 score alone must not displace an available proof attempt.
    forward = None
    for x in piece_vertices(logits, lo, hi, target, chain.outputs, deadline, max_patterns=2):
        if forward is None:
            forward = original_forward(model, decls)
        scores = forward(x)[0]
        if monotonic() < deadline and bool((scores >= scores[target]).sum() > 1):
            return x.float()
    return None


def _classifier(model, spec, device, deadline, *, method, joint, vertices):
    """Match the complete graph and property before proposal or certification."""
    import onnx
    from google.protobuf.message import DecodeError
    if not monotonic() < deadline:
        return False, None
    try:
        chain = read_dense(model, device)
        layers = chain.layers
        if (not 2 <= chain.outputs <= 128 or not 2 <= len(layers) <= 10
                or any(len(b) > 1024 for _, b in layers)):
            return False, None
        prop, target, decls = _property(spec, chain.inputs, chain.outputs)
        box = _proof_box(prop, device)
        attempt(method, "recognition", "recognized", "dense ReLU classifier and complete TOP1 disjunction")
        if vertices and monotonic() < deadline:
            attempt(method, "search", "started", "fixed activation vertices")
            try:
                candidate = _vertex(chain, prop, target, model, decls, deadline)
            except (ArithmeticError, ImportError, RuntimeError, ValueError, OSError) as exc:
                attempt(method, "search", "failed", type(exc).__name__)
            else:
                if candidate is not None:
                    return False, candidate
                attempt(method, "search", "inconclusive", "no vertex accepted")
        if not monotonic() < deadline:
            return False, None
        # Both Gemm and MatMul/Add have already been validated and lowered.
        # Pair detection checks the actual signed map. Joint bounds apply to
        # the retained hidden maps, with their original rounding allowances.
        second_bound = prefix_bound = None
        if joint and len(layers) >= 3:
            from act.back_end.solver.cora_cover import prefix_bound, second_bound
        attempt(method, "coverage", "started", "dense ReLU phase cover")
        proved = prove_margin(box, layers, target, deadline, paired=None, fixed_screen=True,
                              second_bound=second_bound, prefix_bound=prefix_bound)
        return proved, None
    except (ArithmeticError, LookupError, RuntimeError, TypeError, ValueError,
            OSError, DecodeError, onnx.checker.ValidationError) as exc:
        attempt(method, "adapter", "failed", type(exc).__name__)
        log.info("[%s] no classifier certificate (%s)", method, exc)
        return False, None


def solve_classifier(onnx_path, vnnlib_path, device, deadline):
    """Only a full phase proof can certify. Candidates still require runner replay."""
    return _classifier(onnx_path, vnnlib_path, device, deadline,
                       method="solve_classifier", joint=True, vertices=True)


def prove_classifier(model, spec, device, deadline, *, method, joint):
    """Keep proof-only callers separate from the dispatcher's proposal contract."""
    proved, _ = _classifier(model, spec, device, deadline, method=method, joint=joint, vertices=False)
    return proved


def prove_split(onnx_path, vnnlib_path, device, deadline):
    return prove_classifier(onnx_path, vnnlib_path, device, deadline, method="prove_split", joint=False)
