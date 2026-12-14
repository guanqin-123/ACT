# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Independent exact minima for correlated ReLU phase substitutions."""

from dataclasses import replace
from itertools import permutations, product
from math import inf
import unittest

import torch

from act.back_end.bab.affine_basis import AffineBasis, build_basis
from act.back_end.bab.bab import compute_forward_bounds, gather_input_spec_layers, seed_from_input_specs
from act.back_end.bab.soundness_regressions import _dense, _net, _RELU
from act.back_end.bab.substitution import Prefix, _double_root, search
from act.back_end.net_factory import _lt_assert_top1, _lt_input
from act.util.device_manager import initialize_device


def _double(values):
    return torch.tensor(values, dtype=torch.float64)


def _chain(order=(0, 1, 2)):
    """y = ReLU(x), v = ReLU(2y - 1/2), w = ReLU(v - 1/2), f = y - 2v + 3w.

    Expand by hand in x and the three residuals at slopes 1/4, 1/2, 3/4.
    Split order can differ arbitrarily from residual dependency order.
    """
    idx = torch.tensor(order)
    rows = [0, *(i + 1 for i in order)]
    return AffineBasis(
        coeff=_double([[5/16, 5/4, 1/4, 3], [1, 0, 0, 0],
                       [1/2, 2, 0, 0], [1/4, 1, 1, 0]])[rows],
        bias=_double([-19/16, 0, -1/2, -3/4])[rows],
        lower=_double([-1, 0, 0, 0]), upper=_double([1, 3/4, 3/4, 3/8]),
        columns=idx + 1, slope=_double([1/4, 1/2, 3/4])[idx],
        lo=_double([-1, -1/2, -1/2])[idx], hi=_double([1, 3/2, 1])[idx], input_dim=1,
    )


def _corner_minimum(selected, phases, q):
    """Enumerate the 16 corners of the Lagrangian box using scalar operations.

    At a selected neuron an independent z variable replaces its residual.
    All operands and intermediate results here are exactly representable dyadics.
    """
    ends = [(-1, 1), (0, 3/4), (0, 3/4), (0, 3/8)]
    for i, on in zip(selected, phases, strict=True):
        ends[i + 1] = (0, (1, 3/2, 1)[i] if on else (-1, -1/2, -1/2)[i])
    best = inf
    for x, *values in product(*ends):
        residual = values.copy()
        for i, on in zip(selected, phases, strict=True):
            residual[i] = (on - (1/4, 1/2, 3/4)[i]) * values[i]
        y = x/4 + residual[0]
        v = (2*y - 1/2)/2 + residual[1]
        w = (v - 1/2)*3/4 + residual[2]
        pre = (x, 2*y - 1/2, v - 1/2)
        penalty = sum(t * (pre[i] - values[i]) for i, t in zip(selected, q, strict=True))
        best = min(best, y - 2*v + 3*w + penalty)
    return best


def _concrete_minimum(selected, phases):
    # The whole network is affine between consecutive knots. Every phase
    # intersection has endpoints in this list. At zero both phases are legal.
    best = inf
    for x in (-1, 0, 1/4, 1/2, 1):
        y = max(x, 0)
        v = max(2*y - 1/2, 0)
        w = max(v - 1/2, 0)
        pre = (x, 2*y - 1/2, v - 1/2)
        if all((2*on - 1)*pre[i] >= 0 for i, on in zip(selected, phases, strict=True)):
            best = min(best, y - 2*v + 3*w)
    return best


def _promoted_basis(net):
    box = seed_from_input_specs(gather_input_spec_layers(net))
    root = compute_forward_bounds(net, box.lb, box.ub)[0]
    local, bounds = _double_root(net, root)
    return build_basis(local, bounds, _double([1, -1]))


class SubstitutionBoundsTests(unittest.TestCase):
    def test_all_prefixes_and_split_orders(self):
        for order in permutations(range(3)):
            for depth in range(1, 4):
                selected = order[:depth]
                prefix = Prefix.make(_chain(order), depth)
                phases = list(product((False, True), repeat=depth))
                signs = torch.tensor(phases)
                concrete = _double([_concrete_minimum(selected, p) for p in phases])
                for q in ((0, 0, 0), (-3/4, 1/2, 5/4), (2, -1/8, -3)):
                    multiplier = _double(q[:depth]).expand(len(phases), -1)
                    values, _ = prefix.bound(signs, multiplier)
                    exact = _double([_corner_minimum(selected, p, q[:depth]) for p in phases])
                    self.assertTrue((values <= exact).all())
                    torch.testing.assert_close(values, exact, atol=1e-10, rtol=0)
                    trial, _ = prefix.trial(signs, multiplier, iterations=3)
                    self.assertTrue((trial <= concrete).all())

    def test_known_optimum_and_unfinished_partitions(self):
        basis = _chain()
        self.assertEqual(_concrete_minimum((), ()), -.5)
        for chunk in (1, 3, 10):
            for threshold, expected in ((-.75, True), (-.5, False), (0., False)):
                proved, _ = search(basis, _double(threshold), inf, chunk=chunk)
                self.assertEqual(proved, expected)
        for kwargs in (dict(max_nodes=1), dict(frontier_cap=1)):
            self.assertFalse(search(basis, _double(-.75), inf, **kwargs)[0])
        self.assertFalse(search(basis, _double(-.75), 0.)[0])

    def test_nonfinite_and_strict_guard(self):
        basis = _chain()
        for value in (inf, -inf, float("nan")):
            self.assertFalse(search(basis, _double(value), inf)[0])
            bias = basis.bias.clone()
            bias[0] = value
            self.assertFalse(search(replace(basis, bias=bias), _double(0), inf)[0])
        # A constant positive gap inside the original FP32 guard stays open.
        constant = replace(basis, coeff=basis.coeff.clone(), bias=basis.bias.clone())
        constant.coeff[0].zero_()
        constant.bias[0] = 1e-6
        self.assertFalse(search(constant, torch.tensor(0., dtype=torch.float32), inf)[0])
        self.assertTrue(search(constant, _double(0), inf)[0])

    def test_midpoint_cancellation_cannot_prove_a_tie(self):
        # For x in [1, 2], f = w*x - w vanishes at 1. Centering at 1.5
        # rounds w*1.5 upward and makes an unguarded box minimum equal to 1.
        w = float(2**53 + 2)
        basis = AffineBasis(
            _double([[w, 0], [1, 0]]), _double([-w, -1.5]),
            _double([1, 0]), _double([2, .25]), torch.tensor([1]),
            _double([.5]), _double([-.5]), _double([.5]), 1,
        )
        self.assertEqual(1.5*w - w - .5*w, 1)
        self.assertFalse(search(basis, _double(0), inf)[0])

    def test_cancellation_before_basis_is_formed(self):
        initialize_device("cpu", "float32")
        large = float(2**54)
        # The first three terms sum to -x in real arithmetic. Their dot
        # product can lose -1 in FP64. The last two terms cancel exactly.
        net = _net("unstable_sum", _lt_input([1, 1], 1., 2.) + [
            _dense([[1.]] * 5, [0., 0., 0., -1.5, -1.5]), _RELU,
            _dense([[large, -1., -large, 1., -1.], [0.] * 5], [.2499, 0.]),
            _lt_assert_top1(0),
        ])
        basis = _promoted_basis(net)
        self.assertIsNotNone(basis)
        self.assertFalse(search(basis, torch.tensor(0.), inf, iterations=1)[0])

    def test_multichannel_convolution_bias(self):
        initialize_device("cpu", "float32")
        # Sum of |x_i + 1/4|, with a tie at both inputs equal to -1/4.
        net = _net("channel_bias", _lt_input([1, 1, 1, 2], -1., 1.) + [
            {"kind": "CONV2D", "params": {
                "kernel_size": 1, "in_channels": 1, "out_channels": 2,
                "stride": 1, "padding": 0, "dilation": 1, "groups": 1,
                "input_shape": [1, 1, 1, 2], "output_shape": [1, 2, 1, 2],
                "weight": torch.tensor([1., -1.]).view(2, 1, 1, 1),
                "bias": torch.tensor([.25, -.25]),
            }}, _RELU, {"kind": "FLATTEN", "params": {"start_dim": 1}},
            _dense([[1.] * 4, [0.] * 4], [0., 0.]), _lt_assert_top1(0),
        ])
        basis = _promoted_basis(net)
        self.assertIsNotNone(basis)
        self.assertFalse(search(basis, torch.tensor(0.), inf)[0])
        self.assertTrue(search(basis, torch.tensor(-4.), inf)[0])


if __name__ == "__main__":
    unittest.main()
