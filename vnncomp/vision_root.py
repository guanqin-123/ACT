"""Opt-in root check for the three pinned VNN-COMP image classifiers.

Only an explicit certificate covering all objectives on the entire parsed box
may close a property. Floating-point candidate bounds are diagnostic.
"""
from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
import time

import numpy as np
import torch

from act.back_end.solver.vision.vit_zono import VisionTransformer
from act.back_end.solver.vision.vgg_zono import bound
from act.front_end.vnnlib_loader.vision_models import VGG_SHA, VIT_GRAPHS, load_vgg, load_vit
from act.front_end.vnnlib_loader.vision_box import parse_vision


VIT_SHAS = frozenset(VIT_GRAPHS)
VIT_GUARD = 1e-5
MAX_GENERATORS = 2048
log = logging.getLogger("act.vnncomp.runner")


def _check_box(box, vgg):
    lo, hi, label, rivals = box
    side, classes = (224, 1000) if vgg else (32, 10)
    if (lo.shape != (1, 3, side, side) or hi.shape != lo.shape
            or lo.dtype != np.float64 or hi.dtype != np.float64
            or not np.isfinite(lo).all() or not np.isfinite(hi).all() or not (lo <= hi).all()):
        raise ValueError("invalid image shape or endpoints")
    if (not 0 <= label < classes or not rivals or len(set(rivals)) != len(rivals)
            or any(i == label or not 0 <= i < classes for i in rivals)):
        raise ValueError("invalid output objective")
    if not vgg and len(rivals) != classes - 1:
        raise ValueError("expected all nine ViT competitors")


def _vit(model, digest, device, lo, hi, label, rivals, deadline):
    net = VisionTransformer(load_vit(model, device))
    if net.digest != digest or time.monotonic() >= deadline:
        return False
    with torch.enable_grad():
        lower, stats = net.certify(lo, hi, label, rivals, deadline=deadline)
    if (not isinstance(lower, torch.Tensor) or lower.dtype != torch.float64
            or tuple(lower.shape) != (len(rivals),) or not bool(torch.isfinite(lower).all())):
        raise ArithmeticError("missing or nonfinite ViT margins")
    margin = lower.detach().min().item()
    certified = isinstance(stats, dict) and stats.get("certified") is True
    log.info("[vision-root] vit min_lower=%.12g certified=%s", margin, certified)
    return certified and margin > VIT_GUARD


def _vgg_diagnostic(model, device, lo, hi, label, rivals, deadline):
    # The current VGG pass lacks an interval certificate replay. Even a
    # strictly positive candidate margin cannot establish UNSAT here.
    net = load_vgg(model, device=device, dtype=torch.float64)
    for rival in rivals:
        if time.monotonic() >= deadline:
            break
        rec = bound(net, lo, hi, label, rival, max_generators=MAX_GENERATORS, chunk_size=32)
        low, high = rec["lower"], rec["upper"]
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ArithmeticError("invalid VGG interval")
        log.info("[vision-root] vgg diagnostic rival=%d lower=%.12g upper=%.12g", rival, low, high)


def try_vision_root(onnx, vnnlib, device, deadline) -> str | None:
    """Return None only for an unrecognized graph eligible for the general pipeline."""
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        return "unknown"
    try:
        model = Path(onnx)
        with model.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if time.monotonic() >= deadline:
            return "unknown"
        vgg = digest == VGG_SHA
        if not vgg and digest not in VIT_SHAS:
            return None
        box = parse_vision(Path(vnnlib))
        _check_box(box, vgg)
        lo, hi, label, rivals = box
        if time.monotonic() >= deadline:
            return "unknown"
        if vgg and np.count_nonzero(lo != hi) > MAX_GENERATORS:
            log.info("[vision-root] dense VGG box unsupported")
            return "unknown"
        lo, hi = (torch.as_tensor(x, dtype=torch.float64, device=device) for x in (lo, hi))
        if vgg:
            _vgg_diagnostic(model, device, lo, hi, label, rivals, deadline)
            return "unknown"
        accepted = _vit(model, digest, device, lo, hi, label, rivals, deadline)
        if accepted and time.monotonic() < deadline:
            return "unsat"
    except Exception as exc:
        log.warning("[vision-root] unknown (%s: %s)", type(exc).__name__, exc)
    return "unknown"
