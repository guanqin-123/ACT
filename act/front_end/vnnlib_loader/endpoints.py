"""Outward endpoint conversion for decimal literals and binary32 declarations."""
from __future__ import annotations

import math

import numpy as np

from act.util.device_manager import require_gradual_underflow


def outward_endpoints(values: np.ndarray, *, upper: bool) -> np.ndarray:
    """Enclose each decimal and its binary32 image from a binary64 parse.

    A decimal just beyond a binary32 midpoint can round to that midpoint
    in binary64. Step out by one binary64 ULP *before* the second cast,
    so ties-to-even cannot move a declared bound inward. Only the original
    property reader can prove that an exact singleton needs no expansion.
    """
    require_gradual_underflow()
    values = np.asarray(values)
    if values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("expected finite binary64 endpoints")
    with np.errstate(over="ignore", under="ignore"):
        wide = np.nextafter(values, np.inf if upper else -np.inf)
        single = wide.astype(np.float32).astype(np.float64)
    if not np.isfinite(single).all():
        raise ValueError("binary32 endpoint overflow")
    return (np.maximum if upper else np.minimum)(wide, single)


def outward(literal, upper, *, adjacent=True):
    """Include the real decimal and its image rounded to binary32.

    The extra binary32 neighbor preserves the wider guard used for vector
    properties. In the tighter variant, cast the directed binary64 endpoint
    to avoid rounding inward at a binary32 midpoint.
    """
    require_gradual_underflow()
    value = float(literal)
    if not math.isfinite(value) or abs(value) >= np.finfo(np.float32).max:
        raise ValueError("nonfinite or oversized endpoint")
    direction = math.inf if upper else -math.inf
    wide = math.nextafter(value, direction)
    if adjacent:
        single = float(np.nextafter(np.float32(value), np.float32(direction)))
    else:
        single = float(np.float32(wide))
    if not math.isfinite(single):
        raise ValueError("binary32 endpoint overflow")
    return max(wide, single) if upper else min(wide, single)
