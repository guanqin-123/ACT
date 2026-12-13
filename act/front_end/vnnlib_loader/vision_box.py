"""Strict reader for VNN-LIB 2.0 image boxes with one label and specified rivals."""
from decimal import Decimal
from pathlib import Path
import re
import numpy as np

_NUM = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
_X = re.compile(r"\(assert \(([<>]=) X\[0,(\d+),(\d+),(\d+)\] " + _NUM + r"\)\)")
_Y = r"\(>= Y\[0,(\d+)\] Y\[0,(\d+)\]\)"
_SINGLE = re.compile(r"\(assert " + _Y + r"\)")
_ALT = re.compile(r"\(and " + _Y + r"\)")


def _lines(stream):
    for line in stream:
        code = line.partition(';')[0].strip()
        if code:
            yield code


def parse_vision(path):
    """Return a float64 enclosure including the float32 endpoints, label and rivals."""
    with Path(path).open(encoding='ascii') as src:
        lines = _lines(src)
        if [next(lines, '') for _ in range(2)] != ['(vnnlib-version <2.0>)', '(declare-network N']:
            raise ValueError('unsupported network')
        head = next(lines, '')
        if head == '(declare-input  X float32 [1, 3, 32, 32])':
            size, classes = 32, 10
        elif head == '(declare-input  X float32 [1, 3, 224, 224])':
            size, classes = 224, 1000
        else:
            raise ValueError('unsupported input')
        if next(lines, '') != f'(declare-output Y float32 [1, {classes}])' or next(lines, '') != ')':
            raise ValueError('unsupported output')
        count = 3 * size**2
        vals = np.empty(2 * count, dtype=np.float64)
        rounded_singletons = []
        for i in range(2 * count):
            m = _X.fullmatch(next(lines, ''))
            if not m:
                raise ValueError(f'expected bound at {i}')
            op, c, y, x, value = m.groups()
            row, col = divmod(i // 2, size)
            channel, row = divmod(row, size)
            if (int(c), int(y), int(x), op) != (channel, row, col, ('<=','>=')[i%2]):
                raise ValueError(f'incomplete or unordered box at {i}')
            vals[i] = float(value)
            if size == 32:
                if i%2 == 0:
                    upper_literal = value
                elif vals[i] == vals[i-1]:
                    exact = Decimal.from_float(float(vals[i]))
                    if Decimal(value) != exact or Decimal(upper_literal) != exact:
                        rounded_singletons.append(i//2)
        tail = list(lines)
    if len(tail) == 1:
        pairs = [_SINGLE.fullmatch(tail[0])]
    elif len(tail) >= 3 and tail[0] == '(assert (or' and tail[-1] == '))':
        pairs = [_ALT.fullmatch(line) for line in tail[1:-1]]
    else:
        raise ValueError('unsupported output formula')
    if not all(pairs):
        raise ValueError('invalid inequalities')
    label = int(pairs[0][2])
    rivals = [int(m[1]) for m in pairs]
    if (label >= classes or any(int(m[2]) != label for m in pairs) or
            max(rivals) >= classes or label in rivals or len(set(rivals)) != len(rivals)):
        raise ValueError('invalid classes')
    hi, lo = vals.reshape(1, 3, size, size, 2).transpose(4, 0, 1, 2, 3)
    if not np.isfinite(vals).all() or np.any(hi < lo):
        raise ValueError('invalid input box')
    # VGG diagnostics retain fixed round-trip float32 pixels. For ViT
    # preserve a singleton only if both source literals are exact.
    fhi, flo = hi.astype('f').astype('d'), lo.astype('f').astype('d')
    singleton = (lo == hi) & (lo == flo)
    if rounded_singletons:
        singleton.flat[rounded_singletons] = False
    lb = np.where(singleton, lo, np.minimum(np.nextafter(lo, -np.inf), flo))
    ub = np.where(singleton, hi, np.maximum(np.nextafter(hi, np.inf), fhi))
    if not np.isfinite(lb).all() or not np.isfinite(ub).all():
        raise ValueError('nonfinite endpoint')
    return lb, ub, label, rivals
