"""Check opt-in top-two selection, compact kFSB replay and local proof masks."""

from dataclasses import replace
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from act.back_end.bab.bab import _solve_dual_batch, verify_bab_batched
from act.back_end.bab import dual_probe
from act.back_end.bab.branching.branching import BranchingScores
from act.back_end.bab.branching.filtered import ProbeParents, ProbePolicy, filtered_choices
from act.back_end.bab.climb_ab import _random_mlp
from act.back_end.bab.node import SubproblemBatch, slice_bounds_dict, tensor_storage_bytes
from act.back_end.bab.soundness_regressions import (
    _configs, _dense, _lt_assert_le, _lt_input, _net, _RELU,
)
from act.back_end.core import Bounds
from act.back_end.dual_tf.tf_forward import compute_forward_bounds
from act.back_end.net_factory import NetFactory
from act.back_end.solver.solver_dual import DualSolver
from act.config.config import BackendConfig
from act.front_end.specs import OutKind
from act.util.stats import VerifyStatus
from act.util.device_manager import initialize_device


class FilteredTests(unittest.TestCase):
    def setUp(self):
        x = torch.ones(4, 2)
        self.parents = ProbeParents(
            SubproblemBatch.from_bounds(Bounds(-x, x)),
            SimpleNamespace(c_rows=torch.ones(8, 1), thresholds=x * 0,
                            reference_bounds={lid: Bounds(-x, x) for lid in (8, 2)}),
            torch.arange(4), OutKind.TOP1_ROBUST,
        )
        bad = -torch.inf
        self.scores = BranchingScores(
            per_layer={
                8: torch.tensor([[5., 4.], [4., 5.], [bad, 1.], [bad, bad]]),
                2: torch.tensor([[3., bad], [3., float('nan')], [bad, bad], [bad, bad]]),
            },
            intercept_per_layer={
                2: torch.tensor([[2., 99.], [0., 99.], [5., 99.], [1., 1.]]),
                8: torch.tensor([[3., 0.], [0., 3.], [99., 1.], [1., 1.]]),
            },
        )

    def test_shortlist_chunking_and_masking(self):
        # The primary is also the best intercept. First lane should pick the
        # runner-up intercept and second lane the runner-up primary.
        originals = [v.clone() for v in self.scores.per_layer.values()]
        slots = []

        def replay(parents, net, widths, layers, *args, **kwargs):
            slots.append(layers.numel() * 2)
            return torch.tensor([0., 0., -1., 1.]).repeat(len(layers)), None

        with patch.object(ProbeParents, 'probe', replay):
            for reduce, layers, neurons in (
                ('max', [2, 8, 8], [0, 0, 1]),
                ('min', [8, 8, 8], [0, 1, 1]),
            ):
                out = filtered_choices(None, self.parents, self.scores,
                                       ProbePolicy(7, reduce, top2=True), row_cap=11)
                self.assertEqual(out.valid.tolist(), [True, True, True, False])
                self.assertEqual(out.layers[:3].tolist(), layers)
                self.assertEqual(out.neurons[:3].tolist(), neurons)
                self.assertEqual(slots, [8, 8])
                self.assertIsNone(out.proofs)
                slots.clear()
        for x, original in zip(self.scores.per_layer.values(), originals):
            torch.testing.assert_close(x, original, equal_nan=True)

    def test_top_two_prefers_remaining_intercept_then_primary(self):
        main = torch.tensor([[5., 4., 3.]] * 4)
        backup = torch.tensor([[3., 0., 2.], [3., 0., 0.], [3., 0., 1e-4], [3., 0., torch.nan]])
        scores = BranchingScores(per_layer={1: main}, intercept_per_layer={1: backup})
        with patch.object(ProbeParents, 'probe', return_value=(torch.zeros(16), None)) as probe:
            choices = filtered_choices(None, self.parents, scores,
                                       ProbePolicy(1, 'max', top2=True, learn=True), row_cap=16)
        self.assertEqual(probe.call_args.args[3].tolist(), [[0, 2], [0, 1], [0, 1], [0, 1]])
        self.assertIsNone(choices.proofs)

    def test_unavailable_replay_has_no_certificates(self):
        policy = ProbePolicy(7, 'max', top2=True, learn=True)
        missing = SimpleNamespace(**(vars(self.parents.result) | {"thresholds": None}))
        for result in (None, SimpleNamespace(), missing):
            with patch.object(ProbeParents, 'probe') as probe:
                out = filtered_choices(None, replace(self.parents, result=result),
                                       self.scores, policy, row_cap=16)
            probe.assert_not_called()
            self.assertEqual(out.neurons[:3].tolist(), [0, 1, 1])
            self.assertIsNone(out.proofs)
        replay = SimpleNamespace(dual_margins=None, margins=torch.ones(16, 2))
        with patch.object(DualSolver, 'compute_certified_bound', return_value=replay):
            out = filtered_choices(None, self.parents, self.scores, policy, row_cap=16)
        self.assertEqual(out.neurons[:3].tolist(), [0, 1, 1])
        self.assertIsNone(out.proofs)

    def test_partial_deadline_keeps_proofs_local(self):
        # The second lane has a valid alternative, but its turn never arrives.
        first = torch.tensor([[[False, False], [True, False]]])
        with (patch.object(ProbeParents, 'probe', return_value=(torch.tensor([0., 0., 1., 0.]), first)) as probe,
              patch('act.back_end.bab.branching.filtered.time.monotonic', side_effect=[1., 2.])):
            out = filtered_choices(None, self.parents, self.scores,
                                   ProbePolicy(1, 'max', top2=True, learn=True), row_cap=4, deadline=2.)
        probe.assert_called_once()
        self.assertEqual(out.layers[:3].tolist(), [2, 8, 8])
        self.assertEqual(out.neurons[:3].tolist(), [0, 1, 1])
        self.assertTrue(torch.equal(out.proofs[2][:1], first))
        self.assertFalse(out.proofs[2][1:].any())

    def test_default_probe_count_and_hard_cap(self):
        x = torch.ones(4, 9)
        scores = BranchingScores(per_layer={1: x}, intercept_per_layer={1: x})
        for policy, expected in ((ProbePolicy(7, 'max'), [56, 56]),
                                 (ProbePolicy(7, 'max', top2=True), [16])):
            slots = []

            def replay(parents, net, widths, layers, *args, **kwargs):
                slots.append(layers.numel() * 2)
                return torch.zeros(slots[-1]), None

            with patch.object(ProbeParents, 'probe', replay):
                filtered_choices(None, self.parents, scores, policy, row_cap=56)
            self.assertEqual(slots, expected)

    def test_fallback(self):
        p = ProbePolicy(7, 'max', top2=True, learn=True)
        with patch.object(ProbeParents, 'probe') as probe:
            for cap, deadline in ((3, None), (16, 0.0)):
                out = filtered_choices(None, self.parents, self.scores, p,
                                       row_cap=cap, deadline=deadline)
                self.assertEqual(out.valid.tolist(), [True, True, True, False])
                self.assertEqual(out.neurons[:3].tolist(), [0, 1, 1])
                self.assertTrue(out.proofs is None or not out.proofs[2].any())
            probe.assert_not_called()

    def test_node_budget_and_distinct_probe_paths(self):
        initialize_device('cpu', 'float64')
        with TemporaryDirectory() as directory:
            factory = NetFactory(BackendConfig.from_yaml().generation.net_factory,
                                 output_dir=directory, write_manifest=False)
            for method in ('fsb', 'kfsb'):
                torch.manual_seed(0)
                net = _random_mlp(factory, 47)
                cfg, dual = _configs('climb_refined')
                cfg = replace(cfg, branching_method=method, max_nodes=3, max_depth=8)
                trace = []
                with patch.object(ProbeParents, 'probe', autospec=True, side_effect=ProbeParents.probe) as calls:
                    result = verify_bab_batched(net, DualSolver, cfg, max_batch_size=4,
                                                time_budget_s=60., dual_config=replace(dual, n_iters=12),
                                                trace=trace)
                self.assertEqual(calls.called, method == 'kfsb')
                self.assertIs(result.status, VerifyStatus.UNKNOWN)
                self.assertEqual(result.metadata['nodes'], 3)
                self.assertEqual([wave['K'] for wave in trace], [1, 2])

    def test_proof_semantics(self):
        # One false row, one tie and one sub-tolerance row. Include a
        # non-finite margin and invalid padding. Only dual margins count.
        margins = torch.tensor([[1., -1.], [1., 0.], [1., 1e-13], [1., 1.],
                                [1., torch.inf], [0., 0.], [1., 1.], [-1., -1.]])
        replay = SimpleNamespace(dual_margins=margins.repeat(2, 1), margins=torch.ones(16, 2))
        for kind, first in ((OutKind.TOP1_ROBUST, [[False, False], [False, True]]),
                            (OutKind.UNSAFE_LINEAR, [[True, True], [True, True]])):
            with patch.object(DualSolver, 'compute_certified_bound', return_value=replay):
                choices = filtered_choices(None, replace(self.parents, out_kind=kind), self.scores,
                                           ProbePolicy(7, 'max', top2=True, learn=True), row_cap=16)
            layers, neurons, proofs = choices.proofs
            self.assertEqual(layers[0].tolist(), [8, 2])
            self.assertEqual(neurons[0].tolist(), [0, 0])
            self.assertEqual(proofs[0].tolist(), first)
            self.assertEqual(proofs[1].tolist(), [[False, False], [True, False]])
            self.assertFalse(proofs[2, 1].any())
            self.assertFalse(proofs[3].any())

    def test_compact_mixed_bounds(self):
        box = torch.ones(1, 3, 2, 2)
        lane = torch.arange(6).reshape(3, 2)
        shared = box.expand(3, -1, -1, -1)
        bounds = {1: Bounds((-box).expand_as(shared), shared), 2: Bounds(lane, lane + 1)}
        rows = torch.tensor([2, 0, 2, 1])
        original = slice_bounds_dict(bounds, rows)
        compact = dual_probe._compact_probe_bounds(bounds, rows)
        for lid in bounds:
            self.assertTrue(torch.equal(original[lid].lb, compact[lid].lb))
            self.assertTrue(torch.equal(original[lid].ub, compact[lid].ub))
        self.assertEqual(compact[1].ub.data_ptr(), box.data_ptr())
        self.assertEqual(tensor_storage_bytes((compact[1].ub,)) * len(rows),
                         tensor_storage_bytes((original[1].ub,)))

    def test_compact_dual_replay_equivalence(self):
        # Reverse the two parent phases. Check real dual replay with warm
        # alpha and eta, parent immutability and exact child proof validity.
        for dtype in ('float32', 'float64'):
            initialize_device('cpu', dtype)
            net = _net('probe', _lt_input([1, 2], -1., 1.) + [
                _dense([[1., 1.], [1., -1.], [-1., 1.]], [0., 0., 0.]), _RELU,
                _dense([[1., -1., 1.]], [0.]), _lt_assert_le([1.], 0.5)])
            x = torch.ones(1, 2, dtype=getattr(torch, dtype))
            root, _, _ = compute_forward_bounds(net, -x, x)
            box = Bounds((-x).expand(2, -1), x.expand(2, -1))
            batch = SubproblemBatch.from_bounds(box, 1)
            lid = net.layers[3].id
            batch.split_signs = {lid: x.new_tensor([[[1., 0., 0.]], [[-1., 0., 0.]]])}
            cfg, dual = _configs('babsr')
            result = _solve_dual_batch(
                net=net, assert_layer=net.layers[-1], batched_bounds=box, k_actual=2,
                batch=batch, config=replace(cfg, root_bounds_reuse='plain'),
                dual_config=replace(dual, n_iters=3), optimize=True, root_bounds_dict=root,
            )
            rows = torch.tensor([1, 0])
            parents = ProbeParents(batch.select(rows), result, rows, OutKind.LINEAR_LE)
            before = {key: b.copy() for key, b in result.reference_bounds.items()}
            candidates = torch.tensor([[1, 2], [2, 1]])
            args = (net, {lid: 3},
                    torch.full((2, 2), lid), candidates,
                    torch.ones(2, 2, dtype=torch.bool), torch.arange(2))
            old, no_proofs = parents.probe(*args)
            self.assertIsNone(no_proofs)
            new, proofs = parents.probe(*args, compact=True, learn=True)
            self.assertTrue(torch.isfinite(old).all())
            self.assertTrue(torch.equal(old, new))
            for key, b in result.reference_bounds.items():
                self.assertTrue(torch.equal(b.lb, before[key].lb))
                self.assertTrue(torch.equal(b.ub, before[key].ub))

            # Two diagonals partition the input square into four affine
            # triangles. Their only vertices are the four corners and origin.
            vertices = [(-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0)]
            self.assertTrue(proofs.any())
            for parent, slot, phase in proofs.nonzero().tolist():
                idx = candidates[parent, slot]
                for a, b in vertices:
                    z = (a + b, a - b, b - a)
                    if (2 * parent - 1) * z[0] >= 0 and (1 - 2 * phase) * z[idx] >= 0:
                        self.assertLessEqual(max(0, a + b) - a + b, 0.5)


if __name__ == '__main__':
    unittest.main()
