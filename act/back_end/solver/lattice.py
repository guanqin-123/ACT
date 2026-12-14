"""Exact rational affine comparisons on closed boxes below min/max reductions."""
from collections import deque
from fractions import Fraction
from time import monotonic

import numpy as np


def _possible(coefficients, selector, banks, lo, hi, upper):
    # For the unsafe inequality y >= t, use affine maxima and exchange
    # min with AND, max with OR. For y <= t use minima and dual connectives.
    leaf = []
    for a, b, c in coefficients:
        x = hi[0] if (a > 0) == upper else lo[0]
        y = hi[1] if (b > 0) == upper else lo[1]
        value = a*x + b*y + c
        leaf.append(value >= 0 if upper else value <= 0)
    possible = np.asarray(leaf)[selector]
    for left, right, maximum in banks:
        a, b = possible[left], possible[right]
        possible = np.where(maximum == upper, a | b, a & b)
    return bool(possible.item())


def solve_lattice(graph, lo, hi, upper, threshold, deadline, *, max_boxes=4096):
    """Return a positive count only for complete proofs, or a provisional point."""
    affine, selector, banks = graph
    lo, hi = tuple(map(Fraction, lo)), tuple(map(Fraction, hi))
    if len(lo) != 2 or len(hi) != 2 or any(x > y for x, y in zip(lo, hi)):
        return 0, None
    threshold = Fraction(threshold)
    coeff = [(Fraction(a), Fraction(b), Fraction(c) - threshold) for a, b, c in affine.tolist()]
    frontier = deque([(lo, hi)])
    count = 0
    while frontier:
        if monotonic() >= deadline or count >= max_boxes:
            return 0, None
        lo, hi = frontier.popleft()
        count += 1
        if not _possible(coeff, selector, banks, lo, hi, upper):
            continue
        # On a singleton each comparison is exact. This point can only
        # propose a witness, and is never used to exclude the current box.
        center = tuple((a + b) / 2 for a, b in zip(lo, hi))
        if _possible(coeff, selector, banks, center, center, upper):
            return 0, center
        widths = hi[0] - lo[0], hi[1] - lo[1]
        axis = int(widths[1] > widths[0])
        if not widths[axis]:
            return 0, None
        left, right = list(hi), list(lo)
        left[axis] = right[axis] = center[axis]
        frontier.extend(((lo, tuple(left)), (tuple(right), hi)))
    return (count if monotonic() < deadline else 0), None
