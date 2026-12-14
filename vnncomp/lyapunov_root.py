"""Strict adapters for the audited LSNC and closed-loop invariant graphs."""
from __future__ import annotations

import logging
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from act.back_end.solver.lyapunov import Dynamics, Property, certify, exit_candidates
from vnncomp.graph_contract import identify
from vnncomp.run_evidence import attempt
from vnncomp.box_formula import outward
from vnncomp.witness_check import NUMBER


MODEL_SHA = 'f5f9704f027ba5c7d45674c4a1407c8594f2d75c54f54f660ae872d91ff8c8af'
CART_POLE_SHA = '9e4e6852c3a9cfc13549465b68a7977bacd84705df40dad5eb42b516b8281f47'
UNICYCLE_SHA = '5ccbf8d2678a42b7fb4b81b4c5066c12a32bb725575e6cd037c839c42a448311'
_LAYOUTS = {
    "d616bbaac7464c22c0041a9abfa4c00bdd8f143c3edd2a6f428910bb383c3467": MODEL_SHA,
    "c755a3c99a89ae81df6bc7b55f5693e8ab958732de8a583c8f077c0e113ac6ab": CART_POLE_SHA,
    "fa7e28359b7302361724465d5fce21eabb44cbcc40337e4780e844372126136e": UNICYCLE_SHA,
}
log = logging.getLogger('act.vnncomp.runner')
_NUMBER = f"({NUMBER.pattern})"


def _double(x):
    return torch.tensor(x,dtype=torch.float64,device='cpu')


def _identity(raw, method="try_lyapunov_root"):
    return identify(raw, method=method, references=(MODEL_SHA, CART_POLE_SHA, UNICYCLE_SHA),
                    layouts=_LAYOUTS)


def load_graph(raw, *, method="try_lyapunov_root"):
    """Bind the equations to the same bytes from which all weights are read."""
    if _identity(raw, method) != MODEL_SHA:
        raise ValueError('unrecognized LSNC graph')
    import onnx

    graph = onnx.load_model_from_string(raw).graph
    def read(tensor):
        return _double(onnx.numpy_helper.to_array(tensor).copy())

    w = {t.name:read(t) for t in graph.initializer}
    def constant(index):
        return read(graph.node[index].attribute[0].t)

    # The fixed graph uses both transposed Gemm weights and constant
    # MatMul paths. Their exact identities justify canceling final biases.
    controller = 'controller.net.net.'
    dynamics = 'dynamics.dynamics_relu.model.'
    for i,key in ((124,controller+'0.weight'),(125,controller+'2.weight'),
                  (134,dynamics+'0.weight'),(135,dynamics+'2.weight'),
                  (136,dynamics+'4.weight'),(137,'lyapunov.R')):
        if not torch.equal(w[f'onnx::MatMul_{i}'],w[key].T):
            raise ValueError('mismatched constant path')
    if (not torch.equal(constant(12),constant(46)[2:])
            or not torch.equal(constant(19),constant(22))):
        raise ValueError('mismatched saturation constants')
    return Dynamics(
        tuple(w[controller+key] for key in ('0.weight','0.bias','2.weight')),
        tuple(w[dynamics+key] for key in ('0.weight','0.bias','2.weight','2.bias','4.weight')),
        constant(46),constant(19),constant(58),w['lyapunov.R'],constant(71))


def read_property(path):
    """Accept only the complete ordered slab and 13 specified disjuncts."""
    with Path(path).open(encoding='ascii') as stream:
        code = (s.partition(';')[0].strip() for s in stream)
        lines = iter([s for s in code if s])
    def require(text):
        if next(lines,None)!=text:
            raise ValueError('unsupported Lyapunov property')
    def bound(wrapper,op,variable,index):
        pattern = re.escape(f'({wrapper} ({op} {variable}[0,{index}] ')+_NUMBER+r'\)\)'
        match = re.fullmatch(pattern,next(lines,''))
        if not match:
            raise ValueError('missing or reordered Lyapunov constraint')
        return outward(match[1],op=='<=')

    require('(vnnlib-version <2.0>)')
    require('(declare-network N')
    require('(declare-input  X float32 [1, 6])')
    require('(declare-output Y float32 [1, 8])')
    require(')')
    box = [(bound('assert','<=','X',i),bound('assert','>=','X',i)) for i in range(6)]
    require('(assert (or')
    growth = bound('and','>=','Y',0)
    # Unsafe y<=a must be excluded at the upper enclosure of a.
    exits = [(bound('and','<=','Y',i),bound('and','>=','Y',i)) for i in range(2,8)]
    require('))')
    upper = bound('assert','<=','Y',1)
    lower = bound('assert','>=','Y',1)
    if (next(lines,None) is not None or any(hi<lo for hi,lo in box)
            or any(a>=b for a,b in exits) or not 0.<lower<=upper):
        raise ValueError('unsupported trailing assertion or interval')
    hi,lo = _double(box).T
    left,right = _double(exits).T
    return Property(lo,hi,left,right,growth,lower,upper)


def _validate_transition(w, b, n):
    """Verify all Gemm identities removed in the compressed transfer."""
    eye = torch.eye(5, dtype=w[0].dtype, device=w[0].device)
    identity = eye[:n, :n]
    drive = 16 if n == 4 else 10

    def require(index, weight, bias):
        if not torch.equal(w[index], weight) or not torch.equal(b[index], bias):
            raise ValueError(f"unexpected closed-loop parameters at node {index}")

    def zero(index, weight):
        require(index, weight, torch.zeros_like(b[index]))

    def clip(first, matrix, cap):
        # cap - ReLU(2 cap - ReLU(x + cap)) equals symmetric clipping.
        if not bool((cap > 0).all()):
            raise ValueError("invalid clipping limit")
        require(first, matrix, cap)
        require(first + 2, matrix, -cap)
        require(first + 3, -matrix, cap)
        require(first + 5, -matrix, cap)

    if n == 4:
        zero(9, w[9])  # The inverse actuator coordinate is homogeneous.
        clip(10, eye[:1, :1], eye.new_ones(1))
    zero(6, identity)
    zero(8, eye[:n])
    zero(drive + 1, eye[n:])
    clip(drive + 10, identity, b[drive + 10])
    for i in (0, 2, 4):
        require(i + drive + 16, w[i], b[i])
    zero(5, eye[:1, :2])
    zero(drive + 21, eye[1:2, :2])


def _closed_loop(raw, vnnlib, device, deadline):
    """Bind a shared invariant to an exact operator sequence and full formula."""
    import onnx
    from act.back_end.solver.closed_loop import cover_cart_pole, cover_unicycle
    from vnncomp.box_formula import vector_box

    n, cover = {CART_POLE_SHA: (4, cover_cart_pole),
                UNICYCLE_SHA: (3, cover_unicycle)}[_identity(raw)]
    lo, hi, rest = vector_box(vnnlib, n, 2)
    if list(rest) != ["(assert (<= Y[0,0] 0.0))", "(assert (>= Y[0,1] 0.0))"]:
        return False
    graph = onnx.load_model_from_string(raw).graph
    params = {t.name: _double(onnx.numpy_helper.to_array(t).copy()) for t in graph.initializer}
    w, b = {}, {}
    for i, node in enumerate(graph.node):
        if node.op_type == 'Gemm':
            w[i], b[i] = params[node.input[1]], params[node.input[2]]
    _validate_transition(w, b, n)
    attempt("try_lyapunov_root", "recognition", "recognized",
            "fixed cart-pole invariant" if n == 4 else "fixed unicycle invariant")
    return cover({i: t.to(device) for i, t in w.items()},
                 {i: t.to(device) for i, t in b.items()}, lo, hi, deadline)


def try_lyapunov_root(onnx,vnnlib,device,deadline) -> str | None:
    """Use CPU for six-state active sets and device batches for invariants."""
    if not math.isfinite(deadline) or time.monotonic()>=deadline:
        return None
    try:
        model = Path(onnx)
        if model.stat().st_size>65536:
            return None
        raw = model.read_bytes()
        identity = _identity(raw)
        if identity in (CART_POLE_SHA, UNICYCLE_SHA):
            if _closed_loop(raw, vnnlib, device, deadline) and time.monotonic() < deadline:
                return 'unsat'
            return None
        if identity!=MODEL_SHA:
            return None
        graph, spec = load_graph(raw), read_property(vnnlib)
        attempt("try_lyapunov_root", "recognition", "recognized", "fixed six-state Lyapunov graph")
        result,stats = certify(graph,spec,deadline)
        log.info('[lyapunov-root] certified=%s stats=%s',result,stats)
        if result is True and time.monotonic()<deadline:
            return 'unsat'
    except Exception as exc:
        attempt("try_lyapunov_root", "adapter", "failed", type(exc).__name__)
        log.warning('[lyapunov-root] no certificate (%s: %s)',type(exc).__name__,exc)
    return None


@torch.no_grad()
def lyapunov_candidate(onnx_path, vnnlib_path, device, deadline):
    """Recover a concrete exit from an unresolved affine phase, subject to replay."""
    from vnncomp.onnx_replay import inside_box, original_forward
    from vnncomp.witness_check import original_property, _satisfies

    del device
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        return None
    try:
        if Path(onnx_path).stat().st_size > 65536:
            return None
        graph = load_graph(Path(onnx_path).read_bytes(), method="lyapunov_candidate")
        spec = read_property(vnnlib_path)
        attempt("lyapunov_candidate", "recognition", "recognized", "fixed six-state Lyapunov graph")
        decls = (("X", "float32", (1, 6)), ("Y", "float32", (1, 8)))
        prop = original_property(Path(vnnlib_path).read_text(), *decls)
        forward = original_forward(onnx_path, decls)
        for proposal in exit_candidates(graph, spec, deadline):
            x = inside_box(proposal, vnnlib_path, decls, prop=prop)
            y = forward(x)
            if (_satisfies(prop.assertions, x.flatten().tolist(), y.flatten().tolist())
                    and time.monotonic() < deadline):
                log.info("[lyapunov-root] recovered a phase support point for strict replay")
                return x
    except (ArithmeticError, TimeoutError, ValueError, OSError, RuntimeError,
            LookupError, TypeError, np.linalg.LinAlgError) as exc:
        attempt("lyapunov_candidate", "adapter", "failed", type(exc).__name__)
        log.info("[lyapunov-root] no candidate (%s)", exc)
    return None
