# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Compare affine rows against direct evaluations on tiny root boxes."""

from itertools import product
import unittest

import torch

from act.back_end.bab.affine_basis import build_basis
from act.back_end.bab.bab import compute_forward_bounds, gather_input_spec_layers, seed_from_input_specs
from act.back_end.bab.root_replay import double_root
from act.back_end.bab.soundness_regressions import _dense, _net, _RELU
from act.back_end.core import Bounds
from act.back_end.net_factory import _lt_assert_le, _lt_input
from act.back_end.solver.solver_dual import DualSolver, broadcast_bounds_dict
from act.util.device_manager import initialize_device


def _root(net):
    box = seed_from_input_specs(gather_input_spec_layers(net))
    return compute_forward_bounds(net, box.lb, box.ub)[0]


class AffineBasisTests(unittest.TestCase):
    def test_negative_priority_only_changes_shortlist(self):
        initialize_device("cpu", "float64")
        net = _net("weighted", _lt_input([1, 2], -1., 1.) + [
            _dense([[1., 0.], [0., 1.]], [0., 0.]), _RELU,
            _dense([[3., -1.]], [.25]), _lt_assert_le([1.], 10.),
        ])
        root = _root(net)
        c = root[1].lb.new_ones(1)
        plain = build_basis(net, root, c, limit=1)
        weighted = build_basis(net, root, c, limit=1, negative_weight=8.)
        self.assertEqual(plain.columns.tolist(), [2])
        self.assertEqual(weighted.columns.tolist(), [3])
        torch.testing.assert_close(weighted.coeff[0], plain.coeff[0])
        torch.testing.assert_close(weighted.lower, plain.lower)
        torch.testing.assert_close(weighted.upper, plain.upper)
        full = build_basis(net, root, c, limit=2)
        for field in ("coeff", "bias", "roundoff"):
            torch.testing.assert_close(getattr(weighted, field), getattr(full, field)[[0, 2]])
        for invalid in (float("nan"), float("inf"), 0., -1., True, "8"):
            self.assertIsNone(build_basis(net, root, c, limit=1, negative_weight=invalid))

    def test_shared_slopes_across_skip_and_two_relu_layers(self):
        for dtype in ("float32", "float64"):
            initialize_device("cpu", dtype)
            net = _net("residual_dag", _lt_input([1, 2], -1., 1.) + [
                _dense([[1., 0.], [0., 1.], [1., 1.], [0., 0.]], [0., 0., 2., -1.]), _RELU,
                dict(_dense([[1.5, 0., .5, 1.]], [-1.]), preds=[3]),
                dict(_dense([[0., -.75, 0., 0.]], [-.375]), preds=[3]),
                {"kind": "ADD", "params": {}, "inputs": {"x": 4, "y": 5}, "preds": [4, 5]},
                _RELU, _dense([[-1.]], [.25]), _lt_assert_le([1.], 10.),
            ])
            root = _root(net)
            local, replay = double_root(net, root)
            make = replay.boxes[1].lb.new_tensor
            c = make([1.])
            alpha = {3: make([.125, .75, 0., 1.]), 7: make([.125])}
            # The objective negates the second ReLU. Its chord propagates
            # negative and positive coefficients to x and y, respectively.
            l, u = replay.boxes[7].lb.item(), replay.boxes[7].ub.item()
            self.assertAlmostEqual(l, -2.125)
            self.assertAlmostEqual(u, 1.75)
            # x+y+2 touches zero. Its outward guard leaves a tiny residual.
            l3, u3 = replay.boxes[3].lb[0, 2], replay.boxes[3].ub[0, 2]
            self.assertLess(l3.item(), 0.)
            slope3 = u3 / (u3 - l3)
            chord = u / (u - l)
            x, y = make(list(product([-1., -.5, 0., .5, 1.], repeat=2))).T
            z = 1.5 * x.relu() - .75 * y.relu() + .5 * (x + y + 2) - 1.375
            inputs = torch.stack((x, y, x.relu() - .5 * x, y.relu() - .75 * y,
                                  (1. - slope3) * (x + y + 2.), z.relu() - chord * z), dim=1)
            targets = torch.stack((.25 - z.relu(), z, x, y, x + y + 2.), dim=1)
            for limit in (0, 1, 2, 64):
                basis = build_basis(local, replay, c, alpha, limit)
                k = min(4, limit)
                self.assertEqual(basis.input_dim, 2)
                self.assertEqual(basis.columns.tolist(), [5, 2, 3, 4][:k])
                torch.testing.assert_close(basis.slope, make([chord, .5, .75, slope3])[:k])
                torch.testing.assert_close(basis.lo, make([l, -1., -1., l3])[:k])
                torch.testing.assert_close(basis.hi, make([u, 1., 1., u3])[:k])
                torch.testing.assert_close(basis.lower, make([-1., -1., 0., 0., 0., 0.]))
                torch.testing.assert_close(basis.upper, make([1., 1., .5, .75, -slope3 * l3, -chord * l]))
                torch.testing.assert_close(inputs @ basis.coeff.T + basis.bias, targets[:, :1 + k])
            initialize_device("cpu", "float64")
            dual = DualSolver().compute_certified_bound(
                local, replay.boxes, c[None], alpha={lid: a[None] for lid, a in alpha.items()})
            a = basis.coeff[0]
            lower = (a * torch.where(a < 0, basis.upper, basis.lower)).sum() + basis.bias[0]
            torch.testing.assert_close(lower, dual.dual_margins[0])

    def test_convolution_and_flatten_without_alpha(self):
        initialize_device("cpu", "float64")
        net = _net("residual_conv", _lt_input([1, 1, 2, 3], -1., 1.) + [
            {"kind": "CONV2D", "params": {
                "kernel_size": 2, "in_channels": 1, "out_channels": 1,
                "stride": 1, "padding": 0, "dilation": 1, "groups": 1,
                "input_shape": [1, 1, 2, 3], "output_shape": [1, 1, 1, 2],
                "weight": torch.tensor([[[[1., -1.], [.5, 0.]]]]), "bias": torch.tensor([.25]),
            }}, _RELU, {"kind": "FLATTEN", "params": {"start_dim": 1}},
            _dense([[-1., 2.]], [.5]), _lt_assert_le([1.], 10.),
        ])
        root = _root(net)
        basis = build_basis(net, root, root[1].lb.new_ones(1))
        self.assertEqual(basis.columns.tolist(), [7, 6])
        x = root[1].lb.new_tensor(list(product([-1., 1.], repeat=6)))
        z = x[:, :2] - x[:, 1:3] + .5 * x[:, 3:5] + .25
        r = z.relu() - (2.75 / 5.) * z
        y = .5 - z[:, 0].relu() + 2 * z[:, 1].relu()
        observed = torch.cat((x, r), dim=1) @ basis.coeff.T + basis.bias
        torch.testing.assert_close(observed, torch.stack((y, z[:, 1], z[:, 0]), dim=1))

    def test_no_unstable_neurons(self):
        initialize_device("cpu", "float32")
        net = _net("stable", _lt_input([1, 1], -1., 1.) + [
            _dense([[1.], [1.]], [2., -2.]), _RELU, _lt_assert_le([1., 1.], 3.),
        ])
        root = _root(net)
        make = root[1].lb.new_tensor
        basis = build_basis(net, root, make([2., 4.]))
        self.assertEqual(len(basis.columns), 0)
        torch.testing.assert_close(basis.coeff, make([[2.]]).double())
        torch.testing.assert_close(basis.bias, make([4.]).double())

    def test_reject_invalid_basis_inputs(self):
        initialize_device("cpu", "float32")
        net = _net("invalid", _lt_input([1, 1], -1., 1.) + [
            _dense([[1.]], [0.]), _RELU, _lt_assert_le([1.], 2.),
        ])
        root = _root(net)
        c = root[1].lb.new_ones(1)
        for bad in (c[None], c.expand(2), c * torch.inf, c * torch.nan):
            self.assertIsNone(build_basis(net, root, bad))
        for bad in (c[None], c * torch.nan, -c, c * 2):
            self.assertIsNone(build_basis(net, root, c, {3: bad}))
        self.assertIsNone(build_basis(net, broadcast_bounds_dict(root, 2), c))
        for lid, box in ((3, Bounds(c[None], -c[None])), (3, Bounds(-c[None], c[None] * torch.inf)),
                         (1, Bounds(c[None] * 0, c[None]))):
            self.assertIsNone(build_basis(net, {**root, lid: box}, c))
        net.by_id[3].kind = "SIGMOID"
        self.assertIsNone(build_basis(net, root, c))


if __name__ == "__main__":
    unittest.main()
