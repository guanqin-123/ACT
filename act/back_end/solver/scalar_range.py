"""Exact range of a scalar ReLU head and interval rejection of unsafe clauses."""
from fractions import Fraction
from itertools import chain, pairwise
import operator

_COMPARE = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
            "=": operator.eq, "==": operator.eq, "!=": operator.ne}


def hinge_range(weights, shifts, multipliers, bias):
    """Extrema of bias + sum c_i ReLU(a_i t + b_i) over the whole real line."""
    terms = [(Fraction(a), Fraction(b), Fraction(c))
             for a, b, c in zip(weights, shifts, multipliers, strict=True)]
    if any(sum(a*c for a, _, c in terms if a*sign > 0) for sign in (-1, 1)):
        raise ValueError("unbounded scalar head")
    knots = {-b / a for a, b, _ in terms if a} or {Fraction()}
    values = [Fraction(bias) + sum(c*max(0, a*x + b) for a, b, c in terms) for x in knots]
    return min(values), max(values)


def _product(left, right):
    corners = [a*b for a in left for b in right]
    return min(corners), max(corners)


def _possible(op, left, right):
    l, h = left
    a, b = right
    if op in ("<", "<="):
        return _COMPARE[op](l, b)
    if op in (">", ">="):
        return _COMPARE[op](h, a)
    if op == "!=":
        return not l == h == a == b
    if op in ("=", "=="):
        return max(l, a) <= min(h, b)
    raise ValueError("unsupported scalar comparison")


def excludes(assertions, inputs, output):
    """Reject a positive Boolean formula on a complete scalar output cover.

    Isolate every numeric guard as a singleton. On each intervening open
    interval a direct scalar guard is constant. Polynomial expressions use
    the closed hull throughout, including both endpoints.
    """
    lo, hi = output
    if lo > hi or any(a > b for a, b in inputs) or not assertions:
        raise ValueError("invalid scalar enclosure")
    cuts = {lo, hi}

    def collect(t):
        if isinstance(t, str):
            if t == "Y_0" or t in inputs_by_name:
                return
            number = Fraction(t)
            if lo < number < hi:
                cuts.add(number)
            return
        if len(t) < 2:
            raise ValueError("empty expression")
        for child in t[1:]:
            collect(child)

    inputs_by_name = {f"X_{i}": interval for i, interval in enumerate(inputs)}
    for assertion in assertions:
        collect(assertion)

    def evaluate(t, interval):
        if isinstance(t, str):
            if t == "Y_0":
                return interval
            if t in inputs_by_name:
                return inputs_by_name[t]
            return (Fraction(t),)*2
        op, *children = t
        args = [evaluate(child, interval) for child in children]
        if op in ("and", "or") and all(type(a) is bool for a in args):
            return (all if op == "and" else any)(args)
        if not all(isinstance(a, tuple) for a in args):
            raise ValueError("mixed Boolean and arithmetic operands")
        if op in _COMPARE and len(args) == 2:
            for j in (0, 1):
                other = children[1-j]
                if (children[j] == "Y_0" and isinstance(other, str)
                        and other != "Y_0" and other not in inputs_by_name):
                    # Its threshold is in cuts or outside the output hull.
                    args[j] = (sum(interval)/2,)*2
            return _possible(op, *args)
        if op == "*":
            acc = (Fraction(1),)*2
            for value in args:
                acc = _product(acc, value)
            return acc
        if op == "-":
            args = [(-b, -a) if j or len(args) == 1 else (a, b) for j, (a, b) in enumerate(args)]
        elif op != "+":
            raise ValueError("unsupported scalar operation")
        return tuple(map(sum, zip(*args)))

    ordered = sorted(cuts)
    for interval in chain(((a, a) for a in ordered), pairwise(ordered)):
        possible = [evaluate(expr, interval) for expr in assertions]
        if not all(type(v) is bool for v in possible):
            raise ValueError("non-Boolean assertion")
        if all(possible):
            return False
    return True
