"""Check reserve caching against fresh matrices and exact network extrema."""
from dataclasses import replace
from fractions import Fraction
from itertools import permutations, product
import unittest

import torch

from act.back_end.bab.affine_basis import AffineBasis
from act.back_end.bab.reserve_template import ReserveTemplate
from act.back_end.bab.substitution import Prefix, rank_splits, search
from act.back_end.bab.tight_dual import ReserveCut, rank_with_cuts
from tests.test_column_audit import _network
from tests.test_substitution_bounds import _chain, _double


def _permutations(basis, template, depth, old):
    # Construct the maps from the column names, independent of cache internals.
    free = [j for j in range(len(basis.lower)) if j not in basis.columns[:depth]]
    perm = torch.tensor([free.index(int(j)) for j in template.order[depth:]], dtype=torch.long)
    targets = [free[j] for j in old.cut.target]
    rows = torch.tensor([targets.index(int(j)) for j in basis.columns[depth:]], dtype=torch.long)
    return perm, rows


class ReserveTemplateTests(unittest.TestCase):
    def test_every_order_matches_fresh_rows(self):
        for order in permutations(range(3)):
            b = replace(_chain(order), roundoff=_double([1e-12, 1e-8, 1e-7, 1e-6]))
            template = ReserveTemplate(b)
            for depth in (3, 0, 2, 1):
                p, c = template.make(depth)
                ref = Prefix.make(b, depth)
                original = ReserveCut.make(b, depth)
                perm, rows = _permutations(b, template, depth, original)
                torch.testing.assert_close(p.matrix, ref.matrix[:, perm])
                for field in ("bias", "selected", "slope", "lo", "hi"):
                    torch.testing.assert_close(getattr(p, field), getattr(ref, field))
                self.assertTrue((p.roundoff >= ref.roundoff).all())
                for field in ("matrix", "absolute"):
                    torch.testing.assert_close(getattr(c, field), getattr(original, field)[rows][:, perm])
                    torch.testing.assert_close(getattr(c.cut, field),
                                               getattr(original.cut, field)[rows][:, perm])
                for field in ("slope", "lo", "hi", "rho", "radius", "bias", "width", "cross"):
                    torch.testing.assert_close(getattr(c.cut, field), getattr(original.cut, field)[rows])
                torch.testing.assert_close(c.cut.extra, original.cut.extra[rows][:, rows])
                self.assertTrue((c.cut.guard >= original.cut.guard[rows]).all())
                self.assertEqual(int(c.cut.matrix[:, c.cut.target].count_nonzero()), 0)
                flags = torch.tensor(list(product((False, True), repeat=depth)), dtype=torch.bool)
                q = _double([.25, -.5, .75])[:depth].expand(len(flags), -1)
                for steps in (0, 3):
                    fresh = original.bound(ref, flags, q, steps=steps)
                    cached = c.bound(p, flags, q, steps=steps)
                    torch.testing.assert_close(fresh, cached, rtol=0, atol=1e-9)

    def test_reuses_storage_after_ranking_and_keeps_unlisted_residuals(self):
        b, _, _ = _network(17)
        self.assertGreater(len(b.lower) - b.input_dim, len(b.columns))
        b, initial = rank_splits(b)
        b, _ = rank_with_cuts(b, initial)
        saved = b.coeff.clone()
        template = ReserveTemplate(b)
        original, root = template.make(0)
        for d in (1, len(b.columns), 0, 2):
            p, c = template.make(d)
            self.assertEqual(p.matrix.shape[1], len(b.lower) - d)
            for view in (p.matrix, c.matrix, c.cut.extra):
                self.assertEqual(view.untyped_storage().data_ptr(),
                                 template.matrix.untyped_storage().data_ptr())
            flags = torch.zeros((3, d), dtype=torch.bool)
            q = torch.zeros((3, d), dtype=torch.float64)
            c.bound(p, flags, q)
        torch.testing.assert_close(b.coeff, saved, rtol=0, atol=0)
        torch.testing.assert_close(root.matrix, template.matrix[1:])
        torch.testing.assert_close(original.matrix, template.matrix[:1])

    def test_exact_minima_and_ties(self):
        rng = torch.Generator().manual_seed(953)
        for seed in (0, 1, 6, 7, 12, 16, 23, 38):
            b, order, grid = _network(seed)
            # Exact rational minima include isolated points and both signs
            # of a zero preactivation, as well as severely rescaled rows.
            template = ReserveTemplate(b)
            for d in range(len(order)+1):
                legal, minima = [], []
                for signs in product((False, True), repeat=d):
                    values = [f for z, f in grid if all((2*s-1)*z[i] >= 0
                                                        for i, s in zip(order, signs))]
                    if values:
                        legal.append(signs)
                        minima.append(min(values))
                flags = torch.tensor(legal, dtype=torch.bool).repeat(4, 1)
                q = torch.randn(flags.shape, dtype=torch.float64, generator=rng)
                q[:len(legal)] = 0
                problem, cut = template.make(d)
                values = (cut.bound(problem, flags, q),
                          cut.cut.bound(problem, flags, q, rounds=1),
                          cut.cut.shifted(problem, flags, q, steps=2, damping=1., rounds=1))
                for observed, exact in zip(torch.stack(values).amax(0).tolist(), minima*4, strict=True):
                    self.assertLessEqual(Fraction(observed), exact, (seed, d))

    def test_fallback_for_smaller_target_count(self):
        b = _chain()
        p, c = ReserveTemplate(b).make(1, count=1)
        ref = Prefix.make(b, 1)
        original = ReserveCut.make(b, 1, 1)
        torch.testing.assert_close(p.matrix, ref.matrix)
        torch.testing.assert_close(c.matrix, original.matrix)
        self.assertEqual(len(c.cut.target), 1)

    def test_search_keeps_a_tie_in_every_subdomain(self):
        # Sum_i |x_i| / 2. At x=0 every prefix of the seven signs is
        # feasible, so even a wide repricing wave cannot prune any lane.
        n = 7
        ones = torch.ones(n, dtype=torch.float64)
        zeros = torch.zeros_like(ones)
        coeff = torch.zeros(n+1, 2*n, dtype=ones.dtype)
        coeff[0, n:] = ones
        coeff[1:, :n] = torch.eye(n, dtype=ones.dtype)
        b = AffineBasis(coeff, torch.zeros(n+1, dtype=ones.dtype),
                        torch.cat((-ones, zeros)), torch.cat((ones, .5*ones)),
                        torch.arange(n, 2*n), .5*ones, -ones, ones, n)
        ok, stats = search(b, zeros[0], float("inf"), column_cuts=True, shifted=True,
                           reserve=True, chunk=11)
        self.assertFalse(ok)
        self.assertEqual(stats["frontier"], 2**n)
        self.assertGreater(stats["reserve_nodes"], 1)
        self.assertEqual(stats["reserve_pruned"], 0)

    def test_zero_candidates_and_invalid_requests(self):
        b = _chain()
        empty = replace(b, coeff=b.coeff[:1], bias=b.bias[:1], columns=b.columns[:0],
                        slope=b.slope[:0], lo=b.lo[:0], hi=b.hi[:0])
        p, c = ReserveTemplate(empty).make(0)
        q = _double([[]])
        new = c.bound(p, q.bool(), q)
        old, _ = Prefix.make(empty, 0).bound(q.bool(), q)
        self.assertLessEqual(float(new), float(old))
        with self.assertRaises(ValueError):
            ReserveTemplate(replace(b, coeff=b.coeff.float()))
        with self.assertRaises(ValueError):
            ReserveTemplate(replace(b, columns=torch.tensor([1, 2, 1])))
        template = ReserveTemplate(b)
        for depth in (-1, len(b.columns)+1):
            with self.assertRaises(ValueError):
                template.make(depth)


if __name__ == "__main__":
    unittest.main()
