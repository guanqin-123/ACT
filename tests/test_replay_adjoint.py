"""Independent direct-sum checks on batched FP64 convolution proof routes."""
import unittest

import torch
from torch.nn import functional as F

from act.back_end.bab.root_replay import _conv_rows


class TestReplayAdjoint(unittest.TestCase):
    def test_values_gradients_and_isolation(self):
        rng = torch.Generator().manual_seed(707)
        for kernel, stride, pad in ((1, 1, 0), (3, 1, 0), (3, 1, 1), (3, 2, 1)):
            for h, w in ((6, 5), (5, 6), (6, 6), (7, 9)):
                with self.subTest(kernel=kernel, stride=stride, h=h, w=w):
                    shape = ((h + 2*pad - kernel)//stride+1, (w + 2*pad - kernel)//stride+1)
                    weights = torch.randn((5, 3, kernel, kernel), dtype=torch.double, generator=rng)
                    seed = torch.randn((4, 5, *shape), dtype=torch.double, generator=rng)
                    seed[2].zero_()
                    seed.requires_grad_()
                    got = _conv_rows(seed, weights, (stride, stride), (pad, pad), (h, w))
                    # Different implementation of the transposed operator.
                    x = torch.randn((4, 3, h, w), generator=rng, dtype=torch.double, requires_grad=True)
                    y = F.conv2d(x, weights, stride=stride, padding=pad)
                    exact, = torch.autograd.grad(y, x, seed)
                    grad, = torch.autograd.grad(got, seed, x)
                    torch.testing.assert_close(got, exact, rtol=1.e-12, atol=2.e-14)
                    torch.testing.assert_close(grad, y, rtol=1.e-12, atol=2.e-14)
                    self.assertEqual(int(got[2].count_nonzero()), 0)
                    if not pad:
                        direct = _conv_rows(seed, weights, (stride, stride))
                        torch.testing.assert_close(got, direct)

    def test_rejects_misalignment_and_single_precision(self):
        seed = torch.ones((2, 4, 3, 4), dtype=torch.double)
        weights = torch.ones((4, 3, 3, 3), dtype=torch.double)
        with self.assertRaises(ValueError):
            _conv_rows(seed, weights, (1, 1), size=(6, 5))
        with self.assertRaises(ValueError):
            _conv_rows(seed.float(), weights.float(), (1, 1))


def _strided(dead=False):
    from act.back_end.bab.patch_replay import StridedRoot
    from act.back_end.bab.soundness_regressions import _net, _RELU
    from act.back_end.core import Bounds
    from act.back_end.net_factory import _lt_input, _lt_assert_top1
    from act.util.device_manager import initialize_device

    initialize_device('cpu', 'float64')
    rng = torch.Generator().manual_seed(510)
    def conv(h, w, channels, outputs, stride):
        return {"kind": "CONV2D", "params": {
            "kernel_size": (3, 3), "in_channels": channels, "out_channels": outputs,
            "stride": (stride, stride), "padding": (1, 1), "dilation": (1, 1), "groups": 1,
            "input_shape": (1, channels, h, w), "output_shape": (1, outputs, h//stride, w//stride),
            "weight": torch.randn(outputs, channels, 3, 3, dtype=torch.double, generator=rng)*.24,
            "bias": torch.randn(outputs, dtype=torch.double, generator=rng)*.09}}
    net = _net('strided', _lt_input([1, 2, 8, 6], -1., 1.) + [
        conv(8, 6, 2, 3, 1), _RELU, conv(8, 6, 3, 5, 2), _RELU,
        conv(4, 3, 5, 4, 1), _RELU, conv(4, 3, 4, 2, 1),
        {"kind": "FLATTEN", "params": {"start_dim": 1, "end_dim": -1}}, _lt_assert_top1(0)])
    if dead:
        net.layers[2].params['bias'][0] = -20.
    p = net.layers[1].params
    box = Bounds(p['lb'].view(1, 2, 8, 6), p['ub'].view(1, 2, 8, 6))
    return StridedRoot(net, box, float("inf"))


class TestPatchOptimization(unittest.TestCase):
    def compare(self, root, layers):
        for lid in layers:
            with self.subTest(parent=lid):
                n = len(root.net.by_id[lid].out_vars)
                ids = torch.tensor([n-1, n//2, 0, n//3, 1, 0])
                rows = torch.eye(n, dtype=torch.double)[ids]
                for rates in ((), (.25, .17, .08, .04)):
                    full = root._optimize(lid, torch.cat((rows, -rows)), float("inf"), rates)
                    local = root._cell_bounds(lid, ids, float("inf"), rates)
                    torch.testing.assert_close(local, full, rtol=1.e-9, atol=1.e-10)
                    lo, neg_hi = local.chunk(2)
                    self.assertTrue(bool((lo <= -neg_hi).all()))
                    self.assertEqual(float(lo[2]), float(lo[5]))
                with self.assertRaises(TimeoutError):
                    root._cell_bounds(lid, ids, 0., (.1,))

    def test_strided_rectangular_two_signs(self):
        self.compare(_strided(), (2, 4, 6, 8))

    def test_pool_residual_both_signs(self):
        from tests.test_patch_replay import _spatial
        from act.back_end.bab.patch_replay import PatchRoot
        self.compare(PatchRoot(*_spatial(), float("inf")), (3, 6, 9, 11))


    def test_zero_channel_is_scoped_to_root(self):
        from unittest.mock import patch
        from act.back_end.bab.root_replay import ReplayedRoot
        from act.back_end.bab.patch_replay import StridedRoot
        root = _strided(dead=True)
        fresh = _strided()
        self.assertEqual(root._live_filters[4][0].tolist(), [1, 2])
        self.assertIsNone(fresh._live_filters[4])
        slots = torch.tensor([0, 13, 2, 23])
        rates = (.2, .1, .05)
        rows = torch.eye(24, dtype=torch.double)[slots]
        local = root._cell_bounds(8, slots, float("inf"), rates)
        dense = root._optimize(8, rows, float("inf"), rates)
        # Disable the compression for an independent full-channel reference.
        with patch.object(StridedRoot, "_conv_adjoint", ReplayedRoot._conv_adjoint):
            full = _strided(dead=True)
            other = full._cell_bounds(8, slots, float("inf"), rates)
            reference = full._optimize(8, rows, float("inf"), rates)
        torch.testing.assert_close(local, other, rtol=1.e-9, atol=1.e-10)
        torch.testing.assert_close(dense, reference, rtol=1.e-9, atol=1.e-10)


class TestPhaseHints(unittest.TestCase):
    def test_sparse_scope_and_reordered_siblings(self):
        from act.back_end.bab.patch_replay import _PhaseHints
        hints = _PhaseHints({4: torch.tensor([0., .4, .6]), 8: torch.tensor([.2])})
        slopes = {4: torch.tensor([[1., .4, .7], [0., .6, .3]]), 8: torch.tensor([[.1], [.9]])}
        prices = {4: torch.tensor([[.1, .9, .7], [.3, .7, .2]]), 8: torch.tensor([[.3], [.7]])}
        hints.capture(slopes, prices)
        p0 = ((4, 1, -1),)
        p1 = ((4, 1, 1),)
        hints.parents = {p0: hints.last[0], p1: hints.last[1]}
        paths = [p + ((8, 0, sign),) for p in (p1,p0) for sign in (-1,1)]
        s = {4: torch.ones(4,3), 8: torch.zeros(4,1)}
        t = {4: torch.zeros(4,3), 8: torch.zeros(4,1)}
        hints.restore(paths, s, t)
        self.assertFalse(hints.parents)
        self.assertTrue(torch.equal(s[4][:,0], torch.ones(4)))
        self.assertTrue(torch.equal(t[4][:,0], torch.zeros(4)))
        for lane, parent in enumerate((1,1,0,0)):
            self.assertTrue(torch.equal(s[4][lane,1:],slopes[4][parent,1:]))
            self.assertTrue(torch.equal(t[8][lane],prices[8][parent]))
        s[4][0].zero_()
        self.assertFalse(torch.equal(s[4][0], s[4][1]))

    def test_bad_initializers_are_projected(self):
        from act.back_end.bab.patch_replay import _PhaseHints
        hints = _PhaseHints({4: torch.tensor([.1, .2])})
        hints.parents[()] = torch.tensor([[float('nan'), -20.], [float('inf'), 2.]])
        slopes, prices = {4: torch.zeros(2,2)}, {4: torch.zeros(2,2)}
        hints.restore([((4,1,1),), ((4,1,-1),)], slopes, prices)
        for v in (slopes[4], prices[4]):
            self.assertTrue(bool(((v>=0) & (v<=1)).all()))

    def test_incomplete_cover_cannot_certify(self):
        root = _strided()
        output = root.order[-2]
        row = torch.zeros(1,24,dtype=torch.double)
        row[0,2] = 1.
        for cap in (1, 2, 7, 20):
            certified, visited = root._phase_cover(output, row, 1.e6, 0., float('inf'),
                                                    max_nodes=cap, inherit=True)
            self.assertIsNone(certified)
            self.assertGreater(visited, 0)
            self.assertLessEqual(visited, cap)
        certified, visited = root._phase_cover(output, row, -1.e6, 0., float('inf'),
                                                max_nodes=1, inherit=True)
        self.assertIsNotNone(certified)
        self.assertEqual(visited, 1)


class TestJointRefinement(unittest.TestCase):
    def test_four_open_rows_share_one_refinement_and_all_must_pass(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from act.back_end.bab.patch_replay import strided_lower_bounds
        rows = torch.eye(6, dtype=torch.double)[:5]
        query = SimpleNamespace(c_rows=rows)
        with patch("act.back_end.bab.patch_replay.StridedRoot") as constructor, \
                patch("act.back_end.bab.affine_basis._valid_root", return_value=True):
            root = constructor.return_value
            root.order = [0, 1, 2, 3]
            root.lower_bounds.return_value = rows.new_tensor([.1, -.7, -.2, -.1, -.3])
            root._optimize.side_effect = [rows.new_tensor([-.6, -.2, -.1, -.2]),
                                          rows.new_tensor([-.4, -.05, .1, -.02])]
            root._phase_cover.side_effect = [(rows.new_tensor(.02), 31), (None, 70)]
            result = strided_lower_bounds(None, None, query, float('inf'))
            self.assertEqual(root._tighten.call_count, 1)
            torch.testing.assert_close(root._tighten.call_args.args[1], rows[1:])
            self.assertEqual(root._phase_cover.call_count, 2)
            torch.testing.assert_close(result, rows.new_tensor([.1, .02, -.05, .1, -.02]))


class TestSpatialBatch(unittest.TestCase):
    def test_chunk_accounts_for_strided_filter_growth(self):
        from types import SimpleNamespace
        from act.back_end.bab.patch_replay import StridedRoot
        from act.back_end.layer_schema import LayerKind as K
        root = object.__new__(StridedRoot)
        root.order = [0, 1, 2, 3, 4, 5, 6, 7, 8]
        root.shapes = {4: (256, 32, 32), 8: (256, 32, 32)}
        def conv(stride, channels):
            weight = torch.empty(1, channels, 3, 3)
            return SimpleNamespace(kind=K.CONV2D, params={"weight": weight, "stride": (stride, stride)})
        relu = SimpleNamespace(kind=K.RELU)
        root.net = SimpleNamespace(by_id={2: conv(1,128), 3: relu, 4: conv(2,128),
                                          5: relu, 6: conv(1,256), 7: relu, 8: conv(1,256)})
        self.assertEqual(root._patch_batch(4), 1024)
        # The last cell sees successively 3, 5, 11 and 13 pixel squares.
        self.assertEqual(root._patch_batch(8), (8 << 20)//(128*13*13))
