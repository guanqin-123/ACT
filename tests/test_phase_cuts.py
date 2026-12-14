# ACT: Abstract Constraint Transformer
# Copyright (C) 2025– ACT Team
#
# Licensed under the GNU Affero General Public License v3.0 or later (AGPLv3+).
# Distributed without any warranty; see <http://www.gnu.org/licenses/>.

"""Small exactly tractable networks and interval checks for cached phase cuts."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from act.back_end.bab.bab import (
    compute_forward_bounds, gather_input_spec_layers, seed_from_input_specs, verify_bab_batched,
)
from act.back_end.bab.multi_neuron import MultiNeuronTerm, compile_term
from act.back_end.bab.node import SubproblemBatch
from act.back_end.bab.phase_cuts import PhaseCuts, find_phase_cuts
from act.back_end.bab.soundness_regressions import _configs, _dense, _net, _RELU
from act.back_end.core import Bounds
from act.back_end.net_factory import _lt_assert_le, _lt_assert_top1, _lt_input
from act.back_end.solver.solver_dual import DualSolver, broadcast_bounds_dict
from act.back_end.solver.solver_torchlp import TorchLPSolver
from act.util.device_manager import initialize_device
from act.util.stats import VerifyStatus


class PhaseTests(unittest.TestCase):
    def _search(self, dtype, weights, bias, time_cap=20.):
        initialize_device("cpu", dtype)
        net = _net("cuts", _lt_input([1, len(weights[0])], -1., 1.) + [
            _dense(weights, bias), _RELU, _dense([[1.] * len(bias)], [0.]), _lt_assert_le([1.], 10.),
        ])
        box = seed_from_input_specs(gather_input_spec_layers(net))
        root = compute_forward_bounds(net, box.lb, box.ub)[0]
        lid = next(layer.id for layer in net.layers if layer.kind == "RELU")
        nu = {lid: box.lb.new_ones(2, len(bias))}
        cuts = find_phase_cuts(net, root, nu, torch.tensor([1]), _configs("babsr")[1],
                               cap=64, max_tensor_mib=0., time_cap=time_cap)
        return cuts, root, lid

    def test_all_partial_assignments(self):
        # scaled copies, negated pairs and x + y + (-x-y) + 3/8 > 0
        weights = [[1., 0.], [0., 1.], [-1., -1.], [2., 0.], [-1., 0.]]
        bias = [.125, .125, .125, -.25, .125]
        for dtype in ("float32", "float64"):
            cuts, root, lid = self._search(dtype, weights, bias)
            self.assertGreaterEqual(cuts.metadata()["phase_cut_pairs"], 2)
            self.assertEqual(cuts.metadata()["phase_cut_triples"], 1)
            make = root[lid].lb.new_tensor
            # Exact box minimum of this affine row. The test data and
            # normalization factors are dyadic, including the scaled copies.
            for ids, coeff, safe in cuts.support[lid]:
                affine = (make(weights)[ids] * coeff[:, :, None]).sum(1)
                exact = (make(bias)[ids] * coeff).sum(1) - affine.abs().sum(1)
                self.assertTrue((safe <= exact).all())
            phases = make(list(product((-1., 0., 1.), repeat=5)))
            signs = phases[:, None].expand(-1, 2, -1).clone()
            inputs = make(list(product([i / 8 for i in range(-8, 9)], repeat=2)))
            z = inputs @ make(weights).T + make(bias)
            inside = ((phases[:, None] * z) >= 0).all(-1)
            batch = SubproblemBatch.from_bounds(Bounds(-torch.ones_like(phases), torch.ones_like(phases)))
            batch.split_signs = {lid: signs}
            changed = cuts.apply(batch)
            self.assertTrue(torch.equal(signs[:, 0], phases))
            self.assertTrue(torch.equal(changed.split_signs[lid][:, 0], changed.split_signs[lid][:, 1]))
            self.assertTrue(((changed.split_signs[lid][:, :1] * z >= 0).all(-1)[inside]).all())
            boxes = broadcast_bounds_dict(root, len(signs))
            original = boxes[lid].lb.clone()
            bounds = cuts.tighten(boxes, batch.split_signs)[lid]
            self.assertTrue(torch.equal(original, boxes[lid].lb))
            self.assertGreater(cuts.metadata()["multi_bound_tightenings"], 0)
            self.assertTrue((bounds.lb <= bounds.ub).all())
            self.assertTrue(((z >= bounds.lb[:, None]) & (z <= bounds.ub[:, None]))[inside].all())
            # A later unsplit batch cannot inherit any of those restrictions.
            self.assertIs(cuts.tighten(boxes, None), boxes)

    def test_negative_lower_and_outward_rounding(self):
        for dtype in (torch.float32, torch.float64):
            # 3 z0 - 2 z1 >= -1. On z1 >= 0 we have z0 >= -1/3.
            # On z0 <= 0 we have z1 <= 1/2 instead.
            cuts = PhaseCuts(support={4: [(torch.tensor([[0, 1]]),
                                          torch.tensor([[3., -2.]], dtype=dtype),
                                          torch.tensor([-1.], dtype=dtype))]})
            box = torch.ones((3, 2), dtype=dtype)
            signs = torch.tensor([[[0., 1.]], [[-1., 0.]], [[0., 0.]]], dtype=dtype)
            out = cuts.tighten({4: Bounds(-box, box)}, {4: signs})[4]
            self.assertLessEqual(Fraction(out.lb[0, 0].item()), Fraction(-1, 3))
            self.assertGreater(out.lb[0, 0], -.334)
            self.assertGreaterEqual(out.ub[1, 1], .5)
            self.assertLess(out.ub[1, 1], .501)
            self.assertTrue(torch.equal(out.lb[2], -box[2]))
            self.assertTrue(torch.equal(out.ub[2], box[2]))

    def test_sparse_dual_term(self):
        # The generated pairs and triples share neurons, and every term
        # must hold over the full input domain after the ReLU.
        weights = [[1., 0.], [0., 1.], [-1., -1.], [2., 0.], [-1., 0.]]
        bias = [.125, .125, .125, -.25, .125]
        for dtype in ("float32", "float64"):
            cuts, root, lid = self._search(dtype, weights, bias)
            term = compile_term(cuts.support, root)
            self.assertIsNotNone(term)
            arities = (term.coefficients[lid] != 0).sum(1)
            self.assertEqual(set(arities.tolist()), {2, 3})
            make = root[lid].lb.new_tensor
            x = make(list(product([i / 8 for i in range(-8, 9)], repeat=2)))
            relu = (x @ make(weights).T + make(bias)).relu()
            lhs = (relu[:, term.pairs[lid]] * term.coefficients[lid]).sum(-1)
            self.assertTrue((lhs >= term.intercepts[lid]).all())
            # Two lanes, three objectives. Exercise both shared and
            # independent nonnegative multipliers.
            nu = make(list(range(30))).reshape(6, 5) / 8 - 2
            for rows in (1, 3):
                lam = make(list(range(2 * rows * term.count))).reshape(2, rows, term.count) / 8
                updated, shift = term.contribution(lid, nu, lam, 3)
                self.assertTrue(((updated @ relu.T) + shift[:, None] <= nu @ relu.T + 1e-5).all())

    def test_cached_dual_strictly_improves_a_bound(self):
        # min_x ReLU(x + 1/8) - ReLU(x - 1/8) is exactly zero. Subtract
        # the cached inequality with multiplier one to cancel both rows.
        for dtype in ("float32", "float64"):
            initialize_device("cpu", dtype)
            net = _net("cuts_dual", _lt_input([1, 1], -1., 1.) + [
                _dense([[1.], [1.]], [.125, -.125]), _RELU,
                _dense([[1., -1.]], [0.]), _lt_assert_le([1.], 1.),
            ])
            box = seed_from_input_specs(gather_input_spec_layers(net))
            root = compute_forward_bounds(net, box.lb, box.ub)[0]
            lid = next(layer.id for layer in net.layers if layer.kind == "RELU")
            cuts = find_phase_cuts(net, root, {lid: box.lb.new_ones(1, 2)}, None, _configs("babsr")[1],
                                   cap=64, max_tensor_mib=0., time_cap=10.)
            term = compile_term(cuts.support, root)
            self.assertEqual(term.count, 1)
            solve = DualSolver().compute_certified_bound
            objective = box.lb.new_ones(1, 1)
            old = solve(net, root, objective).margins.item()
            new = solve(net, root, objective, relations=term, lam=box.lb.new_ones(1, 1, 1)).margins.item()
            self.assertGreater(new, old + .1)
            self.assertLessEqual(new, 0.)
            self.assertGreater(new, -.001)

    def test_fixed_replay_projects_negative_cut_multipliers(self):
        # For z0 = z1 on [-1, 1], z0 - z1 >= -1/4 is a valid but
        # deliberately loose cut. A negative multiplier would turn that
        # slack into a spurious positive lower bound for the zero objective.
        box = torch.ones(1, 2)
        root = {1: Bounds(-box, box)}
        support = {1: [(torch.tensor([[0, 1]]), torch.tensor([[1., -1.]]), torch.tensor([-.25]))]}
        term = compile_term(support, root)
        self.assertIsNotNone(term)
        nu, lam = torch.zeros(1, 2), torch.tensor([[[-1.]]])
        updated, shift = term.contribution(1, nu, lam, 1)
        self.assertTrue(torch.equal(updated, nu))
        self.assertEqual(shift.item(), 0.)
        with self.assertRaisesRegex(ValueError, "intercept"):
            term.apply(1, nu, lam, 1)

    def test_closed_tie_no_implication(self):
        cuts, _, _ = self._search("float32", [[1.], [-1.]], [0., 0.])
        self.assertFalse(cuts.layers)
        self.assertTrue(cuts.support)

    def test_budget_oom_nonfinite(self):
        def search(**kwargs):
            return self._search("float32", [[1.], [1.]], [.25, -.25], **kwargs)[0]
        with patch.object(DualSolver, "_certify_refine_rows", side_effect=torch.cuda.OutOfMemoryError):
            self.assertFalse(search(time_cap=0.).oom)
            self.assertTrue(search().oom)
        invalid = SimpleNamespace(margins=torch.tensor([torch.inf, torch.nan]))
        with patch.object(DualSolver, "_certify_refine_rows", return_value=invalid):
            cuts = search()
            self.assertFalse(cuts.support)
            self.assertFalse(cuts.layers)
        # Reject finite lower bounds above the corresponding interval
        # upper bound before they reach any of the three reuse paths.
        inconsistent = SimpleNamespace(margins=torch.tensor([3., 3.]))
        with patch.object(DualSolver, "_certify_refine_rows", return_value=inconsistent):
            cuts = search()
            self.assertFalse(cuts.support)
            self.assertFalse(cuts.layers)

    def test_spec_lane_search(self):
        self._verify(phase_cuts=True)

    def test_multi_bounds_search(self):
        self._verify(multi_bounds=True, root_bounds_reuse="plain")

    def test_multi_dual_search(self):
        calls = []
        original = MultiNeuronTerm.contribution

        def checked(term, lid, nu, lam, M):
            calls.append(lid)
            return original(term, lid, nu, lam, M)

        with patch.object(MultiNeuronTerm, "contribution", checked):
            self._verify(multi_dual=True)
            self.assertTrue(calls)
            calls.clear()
            self._verify(multi_dual=True, phase_cuts=True, multi_bounds=True)
            self.assertTrue(calls)

    def test_adaptive_kfsb_against_exact_piecewise_linear_extrema(self):
        initialize_device("cpu", "float32")
        config, dual = _configs("babsr")
        config = replace(config, phase_cuts=True, multi_bounds=True, multi_dual=True,
                         branching_method="kfsb", kfsb_top2=True, kfsb_compact=True,
                         child_policy="adaptive", spec_row_lanes=True,
                         intermediate_refine_iters=0, child_n_iters=2)
        rng = random.Random(123)
        for _ in range(12):
            slopes = [rng.choice([-2, -1, 1, 2]) for _ in range(5)]
            biases = [rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]) / 8 for _ in range(5)]
            weights = [rng.choice([-2, -1, 1, 2]) for _ in range(5)]
            # The two endpoints and all kinks exhaust the possible maxima.
            knots = [-1., 1., *[-b / a for a, b in zip(slopes, biases, strict=True)]]
            exact = max(sum(w * max(0., a * x + b)
                            for a, b, w in zip(slopes, biases, weights, strict=True)) for x in knots)
            for offset, verdict in ((1/16, VerifyStatus.CERTIFIED), (-1/16, VerifyStatus.FALSIFIED)):
                net = _net("cuts_exact", _lt_input([1, 1], -1., 1.) + [
                    _dense([[a] for a in slopes], biases), _RELU,
                    _dense([weights], [0.]), _lt_assert_le([1.], exact + offset),
                ])
                result = verify_bab_batched(
                    net, solver_factory=TorchLPSolver, config=config, max_batch_size=8,
                    time_budget_s=2., dual_config=replace(dual, n_iters=3),
                )
                self.assertEqual(result.status, verdict)

    def _verify(self, **overrides):
        initialize_device("cpu", "float32")
        config, dual = _configs("babsr")
        config = replace(config, branching_method="kfsb", spec_row_lanes=True,
                         intermediate_refine_iters=0, child_n_iters=2, **overrides)
        for bias, verdict in ((.05, VerifyStatus.CERTIFIED), (-.05, VerifyStatus.FALSIFIED)):
            # Two unresolved rivals after the root, one easy rival.
            net = _net("cuts_top1", _lt_input([1, 1], -1., 1.) + [
                _dense([[1.], [1.]], [.125, -.125]), _RELU,
                _dense([[1., 0.], [0., 1.], [0., 1.], [0., 0.]], [bias, 0., 0., -1.]), _lt_assert_top1(0),
            ])
            result = verify_bab_batched(
                net, solver_factory=TorchLPSolver, config=config, max_batch_size=8,
                time_budget_s=10., dual_config=replace(dual, n_iters=3),
            )
            self.assertEqual(result.status, verdict)
            self.assertEqual(result.metadata["phase_cut_pairs"], 1)
            if not config.multi_dual:
                if config.phase_cuts:
                    self.assertGreater(result.metadata["phase_cut_propagations"], 0)
                if config.multi_bounds:
                    self.assertGreater(result.metadata["multi_bound_tightenings"], 0)


if __name__ == "__main__":
    unittest.main()
