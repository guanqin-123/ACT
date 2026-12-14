"""Sparse patch endpoints must enclose the dense support at clipped edges."""
import unittest
import torch
from act.back_end.bab.patch_replay import PatchRoot, screen_spatial
from act.back_end.bab.soundness_regressions import _net, _RELU
from act.back_end.core import Bounds
from act.back_end.net_factory import _lt_input, _lt_assert_top1
from act.front_end.specs import OutKind
from act.util.device_manager import initialize_device


def _spatial():
    initialize_device("cpu", "float64")
    def conv(h, k):
        shape = (1, 1, h, h)
        return {"kind": "CONV2D", "params": {
            "kernel_size": (k, k), "in_channels": 1, "out_channels": 1,
            "stride": (1, 1), "padding": (k//2, k//2), "dilation": (1, 1), "groups": 1,
            "input_shape": shape, "output_shape": shape,
            "weight": torch.arange(k*k, dtype=torch.double).reshape(1, 1, k, k) * .07 - .2,
            "bias": torch.tensor([.02], dtype=torch.double)}}
    net = _net("patch", _lt_input([1, 1, 4, 4], -1., 1.) + [
        conv(4, 1), dict(conv(4, 3), preds=[1]), _RELU, conv(4, 3),
        {"kind": "ADD", "params": {}, "inputs": {"x": 2, "y": 5}, "preds": [2, 5]},
        _RELU,
        {"kind": "AVGPOOL2D", "params": {
            "kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0], "ceil_mode": False,
            "input_shape": [1, 1, 4, 4], "output_shape": [1, 1, 2, 2]}},
        conv(2, 3), _RELU, conv(2, 1),
        {"kind": "FLATTEN", "params": {"start_dim": 1, "end_dim": -1}}, _lt_assert_top1(0)])
    p = net.layers[1].params
    box = Bounds(p["lb"], p["ub"])
    C = torch.eye(4, dtype=torch.double)
    rhs = C.new_full((1, 4), 10.)
    net.layers[-1].params = dict(C=C, c=C.unsqueeze(0), d=rhs, thresholds=rhs, kind=OutKind.UNSAFE_LINEAR)
    return net, box


class TestPatchReplay(unittest.TestCase):
    def test_residual_and_pool_coordinates(self):
        net, box = _spatial()
        root = PatchRoot(net, box, float("inf"))
        for lid in (3, 6, 9, 11):
            size = len(net.by_id[lid].out_vars)
            rows = torch.eye(size, dtype=torch.double)
            dense = root._support(lid, rows)
            coords = torch.unravel_index(torch.arange(size), root.shapes[lid])
            sparse = root._patch(lid, *coords, {k: v.amax() for k, v in root._scales.items()})
            torch.testing.assert_close(dense.lb, sparse.lb, rtol=1.e-9, atol=1.e-10)
            torch.testing.assert_close(dense.ub, sparse.ub, rtol=1.e-9, atol=1.e-10)

    def test_conjunction_and_scope(self):
        net, box = _spatial()
        passed, _ = screen_spatial(net, box, float("inf"))
        self.assertFalse(passed)
        net.layers[-1].params["d"][0, 2] = -10.
        passed, stats = screen_spatial(net, box, float("inf"))
        self.assertTrue(passed)
        self.assertEqual(stats["row"], 2)
        with self.assertRaises(TimeoutError):
            screen_spatial(net, box, 0.)
        with self.assertRaises(ValueError):
            screen_spatial(net, Bounds(box.lb, box.lb), float("inf"))
        net.layers[-1].params["d"] = box.lb.new_zeros((1, 4))
        with self.assertRaises(ValueError):
            screen_spatial(net, box, float("inf"))

    def test_split_lines_are_valid_on_their_own_halfspace(self):
        from act.back_end.bab.root_replay import PhaseBatch
        nu = torch.tensor([[3., -4., -1.], [3., -4., 2.]], dtype=torch.float64)
        batch = PhaseBatch({7: torch.zeros_like(nu)},
                           [((7,0,1),(7,1,1)), ((7,0,-1),(7,1,-1))])
        batch.prices[7].fill_(.25)
        routed = batch.route(7, nu, nu*.3)
        self.assertTrue((routed[0,:2] <= nu[0,:2]).all())
        self.assertTrue((routed[1,:2] >= 0).all())
        self.assertTrue(torch.equal(routed[:,2],nu[:,2]*.3))
        offset = batch.intercept(7, nu, nu.new_ones(3), True)
        self.assertEqual(offset.tolist(), [-1., 0.])
        self.assertEqual(batch.choices(), [(7,2),None])

    def test_cover_requires_both_children_and_strict_margins(self):
        from unittest.mock import patch
        net, box = _spatial()
        root = PatchRoot(net, box, float("inf"))
        def solve(parent, rows, deadline, rates, *, paths):
            if paths == [()]:
                return rows.new_tensor([-.5]), [(4,3)]
            self.assertEqual({path[0] for path in paths}, {(4,3,-1),(4,3,1)})
            return rows.new_tensor([.4, second]), [None, None]
        args = root.order[-2], root.rows[:1], 0., 1.e-9, float("inf")
        with patch.object(root, "_optimize", side_effect=solve):
            second = .2
            self.assertIsNone(root._phase_cover(*args, max_nodes=1)[0])
            lower, count = root._phase_cover(*args)
            self.assertEqual(count, 3)
            self.assertAlmostEqual(float(lower), .2)
            for second in (0., -1., 1.e-11, float('nan')):
                self.assertIsNone(root._phase_cover(*args)[0])
            with self.assertRaises(TimeoutError):
                root._phase_cover(*args[:-1], 0.)


class TestRefinedObjective(unittest.TestCase):
    def test_large_negative_margin_uses_best_refined_combination(self):
        from unittest.mock import patch
        net, box = _spatial()
        root = PatchRoot(net, box, float('inf'))
        def optimize(parent, rows, deadline, rates):
            values = rows.new_zeros(len(rows))
            if len(rates) == 112:
                values[1] = 7.
                picked.append(rows[1:2])
            return values
        picked = []
        with patch.object(root, '_optimize', side_effect=optimize), \
                patch.object(root, '_tighten', return_value=0), \
                patch.object(root, '_phase_cover', return_value=(None, 9)) as cover:
            result, info = root.screen(float('inf'))
        self.assertFalse(result)
        self.assertEqual(info['phase_boxes'], 9)
        self.assertEqual(info['refined_margin'], -3.)
        torch.testing.assert_close(cover.call_args.args[1], picked[0])


class PhaseSearchTests(unittest.TestCase):
    def test_missing_lane_or_split_never_completes(self):
        from act.back_end.bab.phase_cover import cover_phases

        def truncated(paths):
            if paths == [()]:
                return torch.tensor([-1.]), [(4, 2)]
            return torch.tensor([1.]), [None] * len(paths)

        for budget in (0, 1, 2, 3):
            bound, count = cover_phases(truncated, 0., 0., float("inf"), max_nodes=budget)
            self.assertIsNone(bound)
            self.assertLessEqual(count, budget)

    def test_distinct_children_and_complete_paths(self):
        from act.back_end.bab.phase_cover import cover_phases
        seen = []

        def evaluate(paths):
            seen.extend(paths)
            scores = [1. if len(path) == 2 else 0. for path in paths]
            return torch.tensor(scores), [(1, len(path)) for path in paths]

        bound, count = cover_phases(evaluate, 0., 0., float("inf"), max_nodes=7, batch_size=2)
        self.assertEqual((float(bound), count), (1., 7))
        self.assertEqual({p for p in seen if len(p) == 2},
                         {((1, 0, i), (1, 1, j)) for i in (-1, 1) for j in (-1, 1)})
