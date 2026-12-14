"""Independent rational oracle for residual cuts on nested one-dimensional networks."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import random
import unittest

import torch

from act.back_end.bab.affine_basis import AffineBasis
from act.back_end.bab.substitution import Prefix, search
from act.back_end.bab.tight_dual import ColumnCut


def _network(seed, n=5):
    """Each z uses x and previous ReLU(z)-s*z terms, with dyadic parameters."""
    rng = random.Random(seed)
    rows, biases, slopes = [], [], []
    lo, hi = [], []
    lower, upper = [-1], [F(3, 2)]
    knots = {lower[0], upper[0]}

    def dot(a, v):
        return sum(c * x for c, x in zip(a, v))

    def evaluate(x):
        coords, pre = [x], []
        for row, b, s in zip(rows, biases, slopes):
            z = dot(row, coords) + b
            coords.append(max(0, z) - s*z)
            pre.append(z)
        return coords, pre

    for index in range(n):
        row = [F(rng.randint(-8, 8), 4) for _ in range(1 + index)]
        row[0] = row[0] or F(-1, 2)
        b = F(rng.randint(-4, 4), 8)
        s = F(rng.randint(0, 8), 8)
        # Find every new zero inside the previous affine segments.
        endpoints = sorted(knots)
        v = [dot(row, evaluate(x)[0]) + b for x in endpoints]
        for x, y, a, c in zip(endpoints, endpoints[1:], v, v[1:]):
            if a * c < 0:
                knots.add(x + (y - x) * (-a) / (c - a))
        # Independent box bounds are intentionally loose. All entries going
        # into the FP64 basis are exactly representable.
        spans = [(c * l, c * u) for c, l, u in zip(row, lower, upper)]
        lo.append(min(F(-1, 8), b + sum(map(min, spans))))
        hi.append(max(F(1, 8), b + sum(map(max, spans))))
        lower.append(0)
        upper.append(max(-s * lo[-1], (1 - s) * hi[-1]))
        rows.append(row)
        slopes.append(s)
        biases.append(b)

    objective = [F(rng.randint(-8, 8), 4) for _ in range(n+1)]
    objective[-1] = -1
    order = rng.sample(range(n), n - seed % 2)
    grid = [(pre, dot(objective, coords)) for coords, pre in map(evaluate, knots)]

    def fp(values):
        return torch.tensor(values, dtype=torch.float64)

    basis = AffineBasis(
        coeff=fp([objective] + [rows[i] + [0]*(n-i) for i in order]),
        bias=fp([0] + [biases[i] for i in order]),
        lower=fp(lower), upper=fp(upper), columns=torch.tensor(order) + 1,
        slope=fp([slopes[i] for i in order]), lo=fp([lo[i] for i in order]),
        hi=fp([hi[i] for i in order]), input_dim=1,
    )
    if seed % 3 == 0:
        # A positive scaling z_i -> c_i z_i also scales its residual by c_i.
        # Offset the affected columns to leave the objective and signs intact.
        scale = fp([1.] + [2.**rng.randint(-80, 80) for _ in range(n)])
        z_scale = scale[basis.columns]
        rows = torch.cat((fp([1.]), z_scale))
        basis = replace(basis, coeff=basis.coeff * rows[:, None] / scale,
                        bias=basis.bias * rows, lower=basis.lower * scale,
                        upper=basis.upper * scale, lo=basis.lo * z_scale, hi=basis.hi * z_scale)
    return basis, order, grid


class TestColumnAudit(unittest.TestCase):
    def test_all_piecewise_minima(self):
        generator = torch.Generator().manual_seed(725)
        gains = 0
        for seed in range(24):
            basis, order, grid = _network(seed)
            for depth in range(len(order)+1):
                # Each phase region is a union of closed segments. Endpoint
                # enumeration includes both choices at z=0, even singletons.
                legal, minima = [], []
                for signs in product((False, True), repeat=depth):
                    values = [y for z, y in grid if all((1 if on else -1)*z[i] >= 0
                                                        for i, on in zip(order, signs))]
                    if values:
                        legal.append(signs)
                        minima.append(min(values))
                phases = torch.tensor(legal, dtype=torch.bool).repeat(5, 1)
                q = torch.randn(phases.shape, generator=generator, dtype=torch.float64)
                q[:len(legal)] = 0
                problem = Prefix.make(basis, depth)
                base, _ = problem.bound(phases, q)
                for count in (0, 1, 3, len(order)):
                    cut = ColumnCut.make(basis, depth, count)
                    bound = cut.bound(problem, phases, q)
                    self.assertTrue((base <= bound).all())
                    gains += int((bound > base + 1e-8).sum())
                    for observed, exact in zip(bound.tolist(), minima * 5, strict=True):
                        self.assertLessEqual(F(observed), exact, (seed, depth, count))
                if depth < len(order):
                    # The next neuron is in the Lagrangian but not yet split.
                    p = Prefix.make(basis, depth+1)
                    cut = ColumnCut.make(basis, depth+1, 3)
                    extra = torch.randn((len(legal)*5, 1), generator=generator, dtype=q.dtype)
                    partial = cut.bound(p, phases, torch.cat((q, extra), 1))
                    for observed, exact in zip(partial.tolist(), minima * 5, strict=True):
                        self.assertLessEqual(F(observed), exact, (seed, depth, "reserved"))

        self.assertGreater(gains, 0)

    def test_single_sign_does_not_broadcast_to_reserve(self):
        # x <= 0 leaves ReLU(-x) active. Broadcasting the first inactive
        # sign onto the reserve would incorrectly certify 1/2 - ReLU(-x).
        def fp(values):
            return torch.tensor(values, dtype=torch.float64)

        basis = AffineBasis(
            coeff=fp([[0, 0, -1], [1, 0, 0], [-1, 0, 0]]),
            bias=fp([.5, 0, 0]), lower=fp([-1, 0, 0]), upper=fp([1, 1, 1]),
            columns=torch.tensor([1, 2]), slope=fp([0, 0]), lo=fp([-1, -1]),
            hi=fp([1, 1]), input_dim=1,
        )
        problem = Prefix.make(basis, 2)
        cut = ColumnCut.make(basis, 2)
        bound = cut.bound(problem, torch.tensor([[False]]), fp([[0, 0]]))
        self.assertLessEqual(float(bound), -.5)
        self.assertAlmostEqual(float(bound), -.5)
        with self.assertRaises(ValueError):
            cut.bound(problem, torch.tensor([[False, False, False]]), fp([[0, 0]]))

    def test_search_must_not_prove_equality_or_violation(self):
        for seed in range(12):
            basis, _, grid = _network(seed)
            threshold = min(y for _, y in grid)
            # Round up by one ulp when the exact optimum is not dyadic.
            t = torch.tensor(float(threshold), dtype=torch.float64)
            if F(float(t)) < threshold:
                t = t.nextafter(torch.full_like(t, torch.inf))
            ok, _ = search(basis, t, float('inf'), chunk=4, column_cuts=True)
            self.assertFalse(ok, seed)
