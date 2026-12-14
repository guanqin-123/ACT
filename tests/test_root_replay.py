"""Independent checks for substitution domains, row identity and endpoint prices."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from act.back_end.bab.affine_basis import build_basis
from act.back_end.bab.climb import LiteralCodec
from act.back_end.bab.climb_residual import column_literals
from act.back_end.bab.endpoint_prices import endpoint_prices
from act.back_end.bab.group_rank import permute
from act.back_end.bab.root_replay import double_root
from act.back_end.bab.soundness_regressions import _dense, _net, _RELU
from act.back_end.bab.substitution import prepare_root, prove_rows, rank_splits
from act.back_end.bab.tight_dual import rank_with_cuts
from act.back_end.core import Bounds
from act.back_end.net_factory import _lt_assert_top1, _lt_input
from act.util.device_manager import initialize_device
from tests.test_affine_basis import _root

INF = float("inf")


def _query(net, alpha=None):
    p = net.layers[-1].params
    return SimpleNamespace(c_rows=-p["C"], thresholds=-p["thresholds"], alpha_state=alpha)


def _endpoint(dtype):
    initialize_device("cpu", dtype)
    s = float(2**(23 if dtype == "float32" else 52))
    net = _net("endpoint", _lt_input([1, 2], -1., 1.) + [
        _dense([[1., 0.], [0., 1.]], [0., 0.]),
        _dense([[s, 0.], [0., 1.], [0., 1.]], [-s, 0., 0.]),
        _dense([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], [-.5, 0., 0.]),
        _RELU, _dense([[-1., 1., -1.], [0., 0., 0.], [0., 0., 0.]], [.25, 0., -10.]),
        _lt_assert_top1(0),
    ])
    net.by_id[1].params["lb"][0, 0] = 1.
    net.by_id[1].params["ub"][0, 0] = 1. + 1. / s
    bounds = _root(net)
    # Poison every candidate hidden box. A proof may use none of them.
    for lid, box in bounds.items():
        if lid > 1:
            bounds[lid] = Bounds(-torch.ones_like(box.lb), -torch.ones_like(box.ub))
    return net, bounds, _query(net)


class TestIndependentReplay(TestCase):
    def test_false_phase_is_never_reused(self):
        for dtype in ("float32", "float64"):
            net, bounds, query = _endpoint(dtype)
            local, replay, lower = prepared = prepare_root(net, bounds, query, INF)
            self.assertLessEqual(lower[0].item(), -.25)
            self.assertGreaterEqual(replay.boxes[5].ub[0, 0].item(), .5)
            self.assertLessEqual(replay.boxes[5].lb[0, 0].item(), -.5)
            for model, boxes in ((net, bounds), (local, replay)):
                basis = build_basis(model, boxes, query.c_rows[0].to(boxes.boxes[0].lb if model is local else bounds[0].lb))
                self.assertEqual(basis.coeff.dtype, torch.float64)
                self.assertEqual(basis.residual_ids.tolist(), [[5]*3, [0, 1, 2]])
            keep = torch.tensor([0])
            for opts in ({}, {"column_cuts": True}, dict(column_cuts=True, shifted=True,
                     expand=True, reuse=True, replay=True, full_columns=True, lane_columns=True)):
                with patch("act.back_end.bab.substitution._double_root", side_effect=AssertionError):
                    remaining, report = prove_rows(net, bounds, query, keep, INF, 200, True,
                                                   prepared=prepared, **opts)
                self.assertEqual(remaining.tolist(), [0])
                self.assertEqual(report[0]["reason"], "depth")

    def test_mismatched_inputs_and_objectives(self):
        net, bounds, query = _endpoint("float32")
        prepared = prepare_root(net, bounds, query, INF)
        keep = torch.tensor([0])
        wrong = {**bounds, 0: Bounds(bounds[0].lb, bounds[0].lb)}
        other = _endpoint("float32")[0]
        swapped = SimpleNamespace(**vars(query))
        swapped.c_rows = swapped.c_rows.flip(0)
        invalid = SimpleNamespace(**vars(query))
        invalid.thresholds = invalid.thresholds - 1.
        with self.assertRaises(TimeoutError):
            prepare_root(net, bounds, query, 0.)
        for graph, boxes, q in ((net, wrong, query), (other, bounds, query),
                                (net, bounds, swapped), (net, bounds, invalid)):
            remaining, reports = prove_rows(graph, boxes, q, keep, INF, 100, True, prepared=prepared)
            self.assertEqual(remaining.tolist(), [0])
            self.assertEqual(reports[0]["reason"], "unsupported")
        net.by_id[3].params["weight"][0, 0] = 0.
        remaining, reports = prove_rows(net, bounds, query, keep, INF, 100, True, prepared=prepared)
        self.assertEqual(remaining.tolist(), [0])
        self.assertEqual(reports[0]["reason"], "unsupported")

    def test_correlated_crown_tightening_and_rowwise_alpha(self):
        initialize_device("cpu", "float64")
        net = _net("correlation", _lt_input([1, 1], -1., 1.) + [
            _dense([[1.], [1.]], [0., 0.]), _RELU,
            _dense([[1., -1.], [-1., 1.]], [.625, -.625]), _RELU,
            _dense([[1., -1.], [-1., 1.], [0., 0.]], [.125, -.5, 0.]), _lt_assert_top1(1),
        ])
        query = _query(net, {3: torch.tensor([[[0., 1.], [1., 0.]]]), 5: torch.ones(1, 2)})
        local, replay, lower = prepare_root(net, _root(net), query, INF)
        # IBP alone gives [-.375, 1.625] and [-1.625, .375].
        self.assertGreater(replay.boxes[5].lb[0, 0].item(), 0.)
        self.assertLess(replay.boxes[5].ub[0, 1].item(), 0.)
        self.assertTrue((lower <= torch.tensor([-1.875, -1.125])).all())

    def test_exact_non_dyadic_decimal_coefficients(self):
        initialize_device("cpu", "float64")
        net = _net("fraction", _lt_input([1, 2], -.7, .1) + [
            _dense([[.1, -.3], [-.4, .1]], [.03, -.11]), _RELU,
            _dense([[.33, -.43], [.12, .71]], [.01, -.05]), _RELU,
            _dense([[1., -2.], [-.5, .6], [4., .125]], [-.27, .31, 0.]), _lt_assert_top1(2),
        ])
        query = _query(net, {3: torch.tensor([[[0., 1.], [.3, .7]]]), 5: torch.ones(1, 2)})
        _, replay, lower = prepare_root(net, _root(net), query, INF)
        for x in product(map(Fraction, (-.7, -.5, -.2, .05, .1)), repeat=2):
            for lid in (2, 4, 6):
                p = net.by_id[lid].params
                z = [Fraction(b) + sum(Fraction(wi) * xi for wi, xi in zip(w, x, strict=True))
                     for w, b in zip(p["weight"].tolist(), p["bias"].tolist(), strict=True)]
                box = replay.boxes[lid+1 if lid < 6 else lid]
                for i, value in enumerate(z):
                    self.assertLessEqual(Fraction(box.lb[0, i].item()), value)
                    self.assertGreaterEqual(Fraction(box.ub[0, i].item()), value)
                x = [max(0, zi) for zi in z]
            for i in (0, 1):
                self.assertLessEqual(Fraction(lower[i].item()), z[2] - z[i])

    def test_same_length_reordered_neuron_ids(self):
        initialize_device("cpu", "float64")
        net = _net("layout", _lt_input([1, 2], -1., 1.) + [
            _dense([[1., 0.], [0., 1.], [1., 1.]], [0., -2., 0.]), _RELU,
            _dense([[1., 0., 1.]], [-.25]), _RELU,
            _dense([[-1.], [0.]], [0., 0.]), _lt_assert_top1(0),
        ])
        local, root = double_root(net, _root(net))
        codec = LiteralCodec.from_net(local)
        expected = torch.tensor([1, 3, 4])
        for limit in (1, 3):
            basis = build_basis(local, root, _query(local).c_rows[0], limit=limit)
            ranked, initial = rank_splits(basis)
            ranked, initial = rank_with_cuts(ranked, initial)
            reversed_basis, _ = permute(ranked, initial, 0, torch.arange(limit).flip(0))
            for b in (basis, ranked, reversed_basis):
                idx = b.columns - b.input_dim
                encoded = column_literals(local, root, b, codec)
                self.assertEqual(encoded.tolist(), expected[idx].tolist())
                # A different order must produce a different mapping even
                # when layer widths and number of unstable neurons agree.
                remapped = replace(b, residual_ids=b.residual_ids.flip(1))
                actual = column_literals(local, root, remapped, codec)
                self.assertEqual(actual.tolist(), expected.flip(0)[idx].tolist())

    def test_extreme_price_parity(self):
        slope = torch.tensor([0., 1.e-40, 1.e-30, .5, 1.-2.**-53, 1.], dtype=torch.double)
        w = slope.new_tensor([[1., 1., -1., .1, 0., 0.], [2., -.5, 1., -1., 1., 0.]])
        u = slope.new_tensor([[-1., 1., 0., 0., -1., 0.], [0., 1., -.2, -.4, -1., 0.]])
        mask = torch.tensor([[False, True, True, False], [False]*4])
        for decided in (mask, ~mask, mask[:, :0]):
            k = decided.size(1)
            eta, left, right = endpoint_prices(w, u, slope)
            eta[:, :k] = torch.where(decided, w[:, :k], eta[:, :k])
            left[:, :k].masked_fill_(decided, 0.)
            right[:, :k].masked_fill_(decided, 0.)
            expected = torch.maximum(w, torch.minimum(u / slope.clamp_min(1.e-30),
                                                     -u / (1. - slope).clamp_min(1.e-30)))
            expected[:, :k] = torch.where(decided, w[:, :k], expected[:, :k])
            l, r = (expected * slope - u).clamp_min(0.), (expected * (1. - slope) + u).clamp_min(0.)
            l[:, :k].masked_fill_(decided, 0.)
            r[:, :k].masked_fill_(decided, 0.)
            for a, b in zip((eta, left, right), (expected, l, r), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            # Singleton at z=0 still costs zero, including for extreme slopes.
            self.assertTrue((torch.maximum(left * 0., right * 0.) == 0.).all())
