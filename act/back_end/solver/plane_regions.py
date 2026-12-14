"""Exact two-input ReLU partitions for the adaptive cruise control constraint.

Each cell has homogeneous integer vertices (x_num, v_num, denominator).
Each intermediate neuron is affine on the cell, with a shared positive
dyadic denominator. Splits keep both sides including their common face.
No inference tolerance or point evaluation participates in the proof.
"""
from fractions import Fraction
from math import gcd, lcm
from time import monotonic

import numpy as np


def _check(condition):
    if not condition:
        raise ValueError("unsupported cruise graph or domain")


def _split(polygon, line):
    """Split a convex polygon with an affine line in homogeneous coordinates."""
    a, b, c = line
    values = [a * x + b * v + c * d for x, v, d in polygon]
    if min(values) >= 0:
        return polygon, None
    if max(values) <= 0:
        return None, polygon
    positive, negative = [], []
    for i, (point, value) in enumerate(zip(polygon, values)):
        previous = values[i - 1]
        if value * previous < 0:
            # The intersection is proportional to previous*point - value*prev_point.
            cross = tuple(p * previous - q * value for p, q in zip(point, polygon[i - 1]))
            divisor = gcd(*cross) * (1 if cross[2] > 0 else -1)
            intersection = tuple(word // divisor for word in cross)
            positive.append(intersection)
            negative.append(intersection)
        if value >= 0:
            positive.append(point)
        if value <= 0:
            negative.append(point)
    return positive, negative


def _relu(polygon, rows, deadline):
    """Keep a distinct affine map in each reachable sign configuration."""
    vals = rows @ np.asarray(polygon, dtype=object).T
    positive = vals.min(1) >= 0
    negative = vals.max(1) <= 0
    mixed = np.flatnonzero(~positive & ~negative)
    rows[negative] = 0
    cells = [(polygon, [])]
    for i in mixed:
        if monotonic() >= deadline or len(cells) > 8192:
            raise TimeoutError
        next_cells = []
        for poly, inactive in cells:
            pos, neg = _split(poly, rows[i])
            if pos:
                next_cells.append((pos, inactive))
            if neg:
                next_cells.append((neg, inactive + [i]))
        cells = next_cells
    for poly, inactive in cells:
        output = rows.copy()
        output[inactive] = 0
        yield poly, output


def _safe_cell(polygon, coefficients, scale):
    """Check positive dynamics slack wherever the output is below 100."""
    # By the checked head y is in (-100, 100.001]. Only y < 100 can violate.
    a, b, c = coefficients
    _, domain = _split(polygon, (a, b, c - 100 * scale))
    if domain is None:
        return True
    # On this cell y is affine, so D=200x+20v+y-(v+y/10)^2 is concave.
    # Nonnegative D on the face y=100 and strict positivity elsewhere at
    # vertices imply strict positivity wherever y<100 by convex combination.
    for x, v, d in domain:
        y = a * x + b * v + c * d
        slack = 100 * d * scale * ((200 * x + 20 * v) * scale + y) - (10 * scale * v + y)**2
        if slack < 0 or (slack == 0 and y < 100 * d * scale):
            return False
    return True


def prove_regions(chain, bounds, deadline):
    """Prove the ACC unsafe formula infeasible on a real box.

    The caller must validate the clipped chain and ACC assertion template, then pass
    (xmin, xmax, vmin, vmax) as exact integers or Fractions. Return the
    number of fully covered cells, or zero if any cell remains unresolved.
    """
    try:
        _check(len(bounds) == 4 and all(type(t) in (int, Fraction) for t in bounds))
        xmin, xmax, vmin, vmax = map(Fraction, bounds)
        _check(xmin < xmax and vmin < vmax and monotonic() < deadline)
        # For y<0 the final conjunction needs 2xy >= v^2 despite x>0.
        # For 0<y<100 it requires 0<=-v<=y/10 and 2xy<=v^2, hence x<1/2.
        # If v>=0, then v=0 and 2xy>0 make those conditions incompatible.
        _check(xmin >= Fraction(1, 2) or vmin >= 0 or vmax <= -10)
        # At y=0 the preceding disjunction also requires D<=0. For v>=5,
        # D=(200x-v^2)+(100-y)(v/5+y/100)>0 by the input condition.
        if vmin >= 5:
            return int(monotonic() < deadline)
        vmax = min(vmax, Fraction(5))
        box = []
        for x, v in ((xmin, vmin), (xmax, vmin), (xmax, vmax), (xmin, vmax)):
            d = lcm(x.denominator, v.denominator)
            box.append((int(d * x), int(d * v), d))

        def visit(index, polygon, rows, scale):
            if monotonic() >= deadline:
                raise TimeoutError
            if index == len(chain):
                return int(_safe_cell(polygon, rows[0], scale))
            if chain[index] is not None:
                (weight, sw), (bias, sb) = chain[index]
                new_scale = max(sw * scale, sb)
                matrix = (weight @ rows) * (new_scale // (scale * sw))
                matrix[:, 2] += bias * (new_scale // sb)
                return visit(index + 1, polygon, matrix, new_scale)
            total = 0
            for cell, affine in _relu(polygon, rows, deadline):
                covered = visit(index + 1, cell, affine, scale)
                if not covered:
                    return 0
                total += covered
            return total

        result = visit(0, box, np.asarray([[1, 0, 0], [0, 1, 0]], dtype=object), 1)
        return result if monotonic() < deadline else 0
    except (IndexError, KeyError, OverflowError, TimeoutError, TypeError, ValueError):
        return 0
