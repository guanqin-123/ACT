"""Exact, independent checks of root relation admission and use."""
from fractions import Fraction as Q
from math import inf
import unittest
from unittest.mock import patch

import numpy as np
import torch

from act.back_end.bab import climb_relations as relations
from act.back_end.bab.relation_replay import (
    DenseStep, dense_prefix, difference_lower_bounds, trusted_input,
)
from act.back_end.bab.soundness_regressions import _dense, _lt_input, _lt_assert_le, _net, _RELU
from act.back_end.core import Bounds
from act.back_end.solver.solver_dual import RelationTerm
from act.config.config import DualConfig
from act.util.device_manager import initialize_device


def minimum(weight, bias, lo, hi):
    """Real minimum using the exact binary values, including subnormals."""
    gap = Q(bias[0]) - Q(bias[1])
    for a, b, l, u in zip(*weight, lo, hi, strict=True):
        d = Q(a) - Q(b)
        gap += min(d * Q(l), d * Q(u))
    return gap


def hidden_net(shared):
    first = _dense([[1.], [1.]], [2., 2.] if shared else [0., 0.])
    second = (_dense([[1., 0.], [0., 1.]], [-1.75, -2.]) if shared else
              _dense([[1., 0.], [.25, 0.]], [-.8, -.3]))
    net = _net("shared", _lt_input([1, 1], -1., 1.) + [
        first, _RELU, second, _RELU, _dense([[-1., 1.]], [0.]), _lt_assert_le([1.], 0.),
    ])
    p = net.by_id[1].params
    return net, Bounds(p["lb"].clone(), p["ub"].clone())


def search(net, box, *, deadline=inf, local=None):
    root = {5: Bounds(-torch.ones(1, 2), torch.ones(1, 2))}
    if local is not None:
        root[3] = local
    # Even an oracle that always predicts ordering cannot authorize a relation.
    samples = {5: torch.tensor([[1., 0.]])}
    with patch.object(relations, "sample_preactivations", return_value=samples):
        return relations.find_root_relations(net, root, box, cap=8, dual_config=DualConfig(),
                                              deadline=deadline)


class RelationTests(unittest.TestCase):
    def setUp(self):
        initialize_device("cpu", "float64")

    def test_dense_endpoints_against_rationals(self):
        rng = np.random.default_rng(42)
        for kind in (np.float32, np.float64):
            near = float(np.nextafter(kind(1), kind(2)))
            tiny = float(np.nextafter(kind(0), kind(1)))
            cases = [
                ([[16384, a], [0, a]], [-16384 - 17*a/16, -17*a/16 + 2.**-11],
                 [1, 1], [1 + 1048579 * 2.**-23]*2) for a in (1/16, 1.)
            ] + [
                ([[near, 1], [1, near]], [1, 1], [-2, -2], [1, 1]),
                ([[tiny, 0], [0, tiny]], [0, 0], [-.125, .5], [1, 1]),
                ([[1, -1], [1, -1]], [2., 2.], [-1, -2], [2, 1]),
                ([[-16384, 1], [0, 1]], [16384., -.25], [-2, -1], [1, 2]),
            ]
            for _ in range(40):
                w = rng.normal(size=(2, 17)) * 2.**rng.integers(-12, 20, size=17)
                boxes = np.sort(rng.normal(size=(2, 17)), axis=0)
                cases.append((w, [rng.uniform(-1, 1), 0.], *boxes))
            for case in cases:
                w, b, lo, hi = [np.asarray(x, dtype=kind).astype(np.float64) for x in case]
                step = DenseStep(w, b, (lo, hi))
                result = difference_lower_bounds([step], np.array([[0, 1]]), inf, backward=False)
                exact = minimum(w, b, lo, hi)
                self.assertLessEqual(Q(result[0]), exact)
                if exact <= 0:
                    self.assertFalse(relations._admit(result, torch.float64).item())

    def test_backward_at_all_exact_breakpoints(self):
        # Each segment between adjacent hinges is affine, so these endpoints
        # attain the exact minimum. Include negative multipliers and shared input.
        rng = np.random.default_rng(81)
        for _ in range(30):
            first = rng.normal(size=(5, 1))
            bias = rng.normal(size=5)
            w = rng.normal(size=(2, 5))
            b = rng.normal(size=2)
            lo, hi = np.array([-1.]), np.array([1.])
            lower = np.nextafter(bias - abs(first[:, 0]), -inf)
            upper = np.nextafter(bias + abs(first[:, 0]), inf)
            steps = [DenseStep(first, bias, (lo, hi), (lower, upper)),
                     DenseStep(w, b, (lower.clip(0, None), upper.clip(0, None)))]
            values = []
            breaks = [-Q(c)/Q(a) for a, c in zip(first[:, 0], bias) if a]
            for point in (Q(-1), Q(1), *[x for x in breaks if -1 < x < 1]):
                h = [max(0, Q(a)*point + Q(c)) for a, c in zip(first[:, 0], bias)]
                values.append(Q(b[0]) - Q(b[1]) + sum(
                    (Q(i)-Q(j))*r for i, j, r in zip(w[0], w[1], h)))
            result = difference_lower_bounds(steps, np.array([[0, 1]]), inf, backward=True)
            self.assertLessEqual(Q(result[0]), min(values))

    def test_strict_phase_and_output_boundaries(self):
        # This point realizes the prohibited phases but does not violate f <= 2^-12.
        y = Q(271, 256)
        a = (y - Q(17, 16))/16
        b = a + Q(1, 2048)
        self.assertEqual((a, b), (-Q(1, 4096), Q(1, 4096)))
        self.assertEqual(max(b, 0) - max(a, 0), Q(1, 4096))
        self.assertFalse(relations._admit(np.array([np.nan, inf, -inf, 0., 1.e-12]), torch.float64).any())

    def test_backward_recovers_shared_hidden_input(self):
        net, box = hidden_net(True)
        result = search(net, box)
        self.assertEqual(result.stats["climb_relation_interval_pairs"], 0)
        self.assertEqual(result.stats["climb_relation_backward_pairs"], 1)
        self.assertEqual(result.term.pairs[5].tolist(), [[0, 1]])
        steps = dense_prefix(net, 5, trusted_input(net, box), box.lb.dtype, inf)
        gap = difference_lower_bounds(steps, np.array([[0, 1]]), inf, backward=True)
        self.assertLessEqual(Q(gap[0]), Q(1, 4))
        self.assertGreater(gap[0], .2499)

    def test_local_predecessor_is_not_a_certificate(self):
        net, box = hidden_net(False)
        local = Bounds(torch.full((1, 2), .9), torch.ones(1, 2))
        result = search(net, box, local=local)
        self.assertEqual(result.term.count, 0)
        self.assertEqual(result.stats["climb_relation_bounded_rows"], 1)
        self.assertEqual(result.stats["climb_relation_insufficient_gap"], 1)

    def test_pending_and_untrusted_paths(self):
        net, box = hidden_net(True)
        self.assertEqual(search(net, box, deadline=0).term.count, 0)
        self.assertEqual(search(net, Bounds(box.lb+.25, box.ub)).term.count, 0)
        for key, value in (("bias", None), ("token_wise", True), ("output_shape", [1, 1, 2]),
                           ("in_features", 21), ("bias", torch.tensor([float("nan"), 1.]))):
            with patch.dict(net.by_id[2].params, {key: value}):
                self.assertEqual(search(net, box).term.count, 0)
        with patch.object(relations, "difference_lower_bounds", side_effect=TimeoutError):
            self.assertEqual(search(net, box).term.count, 0)
        with patch.object(relations, "difference_lower_bounds", return_value=np.array([inf])):
            self.assertEqual(search(net, box).term.count, 0)

    def test_contradictory_sample_is_rejected(self):
        samples = torch.tensor([[1., 0.]] * 128 + [[-1., 0.]])
        pairs, ordered, conflicts = relations._ranked_candidates(samples, 2)
        self.assertEqual((len(pairs), ordered, conflicts), (0, 0, 1))

    def test_multiplier_rounding_and_repeated_columns(self):
        term = RelationTerm({3: torch.tensor([[0, 1], [0, 2]])}, {3: 0}, 2)
        for dtype, power in ((torch.float32, 25), (torch.float64, 54)):
            nu = torch.tensor([[2.**power, 0., 0.]], dtype=dtype)
            lam = torch.ones(1, 1, 2, dtype=dtype, requires_grad=True)
            shifted = term.apply(3, nu, lam, 1)
            values = [Q(float(x)) for x in shifted.detach()[0]]
            self.assertLessEqual(values[0]*2 + sum(values[1:]), Q(2**(power+1) - 2))
            shifted[0, 0].backward()
            self.assertEqual(lam.grad.tolist(), [[[-1., -1.]]])
            self.assertTrue(torch.equal(term.apply(3, nu, lam*0., 1), nu))
