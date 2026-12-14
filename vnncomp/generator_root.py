"""Bind the full generator/discriminator certificate to its exact ONNX graph."""
import logging
import math
from pathlib import Path
import time

import numpy as np
import torch

from act.back_end.interval_arithmetic import Ball
from act.back_end.solver.generator_cover import enclosure, grid
from vnncomp.box_formula import endpoint, vector_box
from vnncomp.graph_contract import identify
from vnncomp.run_evidence import attempt

log = logging.getLogger(__name__)
_GRAPH = '663904293bcf10d746e118de7730e5553b7ace9c1149bd86e77483c37ba5daa3'
_LAYOUTS = {
    "828116def8620b38e8a6251a33043504dfd68f70e1474bd2323e1f103284a174": _GRAPH,
}


def _dot(matrix, vector):
    """Pairwise exact binary32 products, then guarded binary64 sums."""
    products = matrix * vector
    steps = 0
    while products.shape[-1] > 1:
        if products.shape[-1] % 2:
            products = torch.nn.functional.pad(products, (0,1))
        products = products[..., ::2] + products[..., 1::2]
        steps += 1
    radius = (matrix.abs() @ vector.abs()) * ((steps+2)*2.**-52)
    return Ball(products[...,0], radius + 1.e-260)


def read_network(raw, device):
    # The digest fixes every shape operation, normalization, branch, pool,
    # direction of matrix multiplies, opset and scalar output of this graph.
    identify(raw, method="prove_generator", references=(_GRAPH,), layouts=_LAYOUTS)
    import onnx
    g = onnx.load_model_from_string(raw).graph
    params = {}
    tiny = np.array([1], dtype=np.uint32).view(np.float32).astype(np.float64)[0]
    if tiny != 2.**-149:
        raise ArithmeticError('binary32 subnormal input lost')
    tensors = {u.name:torch.from_numpy(onnx.numpy_helper.to_array(u).astype(np.float64)).to(device)
               for u in g.initializer}
    for i,node in enumerate(g.node):
        if node.op_type in ('Gemm','Conv'):
            # ONNX W / (u @ (W_matrix @ v)). Preserve normalization uncertainty
            # as relative error on every stored coefficient, including tiny rows.
            inner, outer, div = g.node[i-3:i]
            w = tensors[div.input[0]]
            d = _dot(tensors[inner.input[0]], tensors[inner.input[1]])
            d = (d * tensors[outer.input[0]]).sum()
            if not bool(d.lo > 0.):
                raise ArithmeticError('unknown spectral denominator')
            relative = float(d.rad/d.lo) * 1.000001 + 2.**-50
            params[i] = w/d.mid, tensors[node.input[2]], relative
        if node.op_type == 'BatchNormalization':
            attrs = {a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
            w,b,m,v = (Ball(tensors[k][:,None,None]) for k in node.input[1:])
            scale = w/(v + attrs['epsilon']).sqrt()
            params[i] = scale, b - m*scale
        if node.op_type == 'Mul' and node.input[0] in tensors:
            params[i] = tensors[node.input[0]]
    return params


def read_property(path):
    lo, hi, lines = vector_box(path, 5, 1)
    if next(lines) != '(assert (or':
        raise ValueError('unknown output formula')
    high = endpoint(lines, 'and', '>=', 'Y', 0)[1]
    low = endpoint(lines, 'and', '<=', 'Y', 0)[1]
    if list(lines) != ['))'] or not low < high:
        raise ValueError('expected two disjoint scalar tails')
    return lo, hi, low, high


def prove_generator(onnx_path, vnnlib_path, device, deadline):
    """Every cell must avoid both unsafe tails, including their endpoints."""
    if time.monotonic() >= deadline or not math.isfinite(deadline):
        return False
    try:
        lo, hi, low, high = read_property(vnnlib_path)
        params = read_network(Path(onnx_path).read_bytes(), device)
        attempt("prove_generator", "recognition", "recognized", "fixed generator and two scalar tails")
        lo,hi = [torch.tensor(a,dtype=torch.float64,device=device) for a in (lo,hi)]
        # Widths can differ by under one float32 ULP. Break such near ties
        # deterministically before concentrating cells on the lower edges.
        axes = sorted((hi-lo).topk(2).indices.tolist())
        boxes = grid(lo,hi,axes,(22,20),powers=(1.4,1.12))
        result = enclosure(params, boxes, axes, deadline, trace=True)
        closed = (result.lo > low) & (result.hi < high)
        log.info('[generator] bounds %.9g .. %.9g, covered %d/%d',
                 float(result.lo.min()),float(result.hi.max()),int(closed.sum()),len(boxes))
        if not bool(closed.all()):
            attempt("prove_generator", "coverage", "incomplete", "open grid cells")
            missed = (~closed.flatten()).nonzero().flatten()[:12]
            log.info('[generator] open cell indices %s, intervals %s', missed.tolist(),
                     torch.cat((result.lo[missed],result.hi[missed]),1).tolist())
        return bool(closed.all()) and time.monotonic() < deadline
    except (OSError, AttributeError, ArithmeticError, ValueError, KeyError,
            RuntimeError, StopIteration, TypeError, IndexError) as exc:
        attempt("prove_generator", "adapter", "failed", type(exc).__name__)
        log.info('[generator] no complete cover (%s)',exc)
        return False
