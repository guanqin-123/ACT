"""Read a complete ordered sequence of paired tensor bounds without an AST per pixel.

Only the large, dense subset is recognized here. Any other form is passed
unchanged to the general parser. The remaining output assertion is parsed there.
"""
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from itertools import product
import math
import re
import sys

_NUM = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
DECIMAL_LITERAL = re.compile(_NUM)
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_DECL = re.compile(rf"\(declare-(input|output)\s+({_IDENT})\s+(?:real|float32|float64)\s+\[([0-9, ]+)\]\)")
_NETWORK = re.compile(rf"\(declare-network\s+{_IDENT}")
_ROW = re.compile(rf"\(assert \(and \(>= ({_IDENT}\[[0-9,]+\]) ({_NUM})\) \(<= \1 ({_NUM})\)\)\)")

@dataclass(frozen=True)
class DenseBox:
    reduced: str
    bounds: tuple[tuple[Decimal, Decimal], ...]


_MAX = Decimal.from_float(sys.float_info.max)


@lru_cache(maxsize=8192)
def _pair(lower: str, upper: str) -> tuple[Decimal, Decimal] | None:
    # Large image inputs repeat many identical pairs. Cache the exact values
    # independently of the target precision used by each parse.
    lo, hi = Decimal(lower), Decimal(upper)
    if not _MAX.copy_negate() <= lo <= hi <= _MAX:
        return None
    return lo, hi


def dense_box(content: str) -> DenseBox | None:
    if len(content) < 1_000_000 or "(assert (and (>= " not in content[:16384]:
        return None
    return _parse_dense(content)

@lru_cache(maxsize=1)
def _parse_dense(content: str) -> DenseBox | None:
    # The key is the full content. Replacing a property at the same path cannot
    # replay stale bounds. Cache only immutable numbers, never device tensors.
    import io
    rows = (s for line in io.StringIO(content) if (s := line.partition(';')[0].strip()))
    header = [next(rows,''),next(rows,'')]
    if header[0] != '(vnnlib-version <2.0>)' or not _NETWORK.fullmatch(header[1]):
        return None
    names = set()
    inputs = []
    output = None
    for line in rows:
        header.append(line)
        if line == ')':
            break
        m = _DECL.fullmatch(line)
        if not m or m[2] in names or output is not None:
            return None
        kind, name, dims = m.groups()
        names.add(name)
        if not re.fullmatch(r'[0-9]{1,9}(?:, *[0-9]{1,9}){0,7}',dims):
            return None
        shape = tuple(map(int,dims.split(',')))
        if min(shape) <= 0 or math.prod(shape) > len(content)//24:
            return None
        if kind == 'input':
            inputs.append((name,shape))
        else:
            output = (name,shape)
    if not inputs or not output or math.prod(output[1]) != 1 or header[-1]!=')':
        return None
    bounds = []
    for name,shape in inputs:
        for coord in product(*(range(n) for n in shape)):
            m = _ROW.fullmatch(next(rows,''))
            if m is None or m[1] != name+'['+','.join(map(str,coord))+']':
                return None
            pair = _pair(m[2], m[3])
            if pair is None:
                return None
            bounds.append(pair)
    line = next(rows,'')
    y = output[0]+'['+','.join('0' for _ in output[1])+']'
    if not re.fullmatch(rf'\(assert \((?:<|>|<=|>=) {re.escape(y)} {_NUM}\)\)',line) or next(rows,None) is not None:
        return None
    return DenseBox('\n'.join([*header,line]),tuple(bounds))
