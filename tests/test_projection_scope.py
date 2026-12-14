"""Check CLIMB proof transfer at a real cut boundary and on mixed fallback rows."""
from itertools import product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from act.back_end.bab.affine_basis import build_basis
from act.back_end.bab.climb import LiteralCodec
from act.back_end.bab.climb_residual import OpenProjection, ResidualCores, column_literals
from act.back_end.bab.node import SubproblemBatch, spec_row_lanes, split_input, split_neurons
from act.back_end.bab.soundness_regressions import _dense, _net, _RELU
from act.back_end.bab.substitution import Prefix, search
from act.back_end.core import Bounds
from act.back_end.net_factory import _lt_assert_le, _lt_input
from act.util.device_manager import initialize_device
from tests.test_affine_basis import _root
from tests import test_row_climb


class ProjectionScopeTests(unittest.TestCase):
    def test_completed_layer_keeps_known_violation_and_partial_wave_gives_no_proof(self):
        # f(x) = .5 - ReLU(ReLU(x) - .25) is negative at x = 1.
        # The first ReLU is stable, so residual indices differ from literal IDs.
        initialize_device("cpu", "float64")
        net = _net("projection", _lt_input([1, 1], -1., 1.) + [
            _dense([[1.], [1.], [1.]], [-2., 0., .5]), _RELU,
            _dense([[0., 1., 0.]], [-.25]), _RELU,
            _dense([[-1.]], [.5]), _lt_assert_le([1.], 10.),
        ])
        root, codec = _root(net), LiteralCodec.from_net(net)
        basis = build_basis(net, root, torch.ones(1, dtype=torch.double))
        self.assertEqual(set(column_literals(net, root, basis, codec).tolist()), {2, 3, 4})
        lift = ResidualCores(max_depth=0)
        settings = dict(column_cuts=True, layout=(net, root, codec), chunk=1, lift=lift)
        t = torch.tensor(0., dtype=torch.float32)
        original = Prefix.trial
        elapsed = [0.]

        def interrupt(*args, **kwargs):
            value = original(*args, **kwargs)
            elapsed[0] = 2.
            return value

        with patch.object(Prefix, "trial", interrupt), patch(
            "act.back_end.bab.substitution.monotonic", side_effect=lambda: elapsed[0]
        ):
            proved, info = search(basis, t, 1., **settings)
        self.assertFalse(proved)
        self.assertEqual((info["reason"], info["nodes"]), ("time", 1))
        self.assertIsNone(lift.partition)
        proved, info = search(basis, t, float("inf"), max_nodes=4, **settings)
        self.assertFalse(proved)
        self.assertEqual(info["reason"], "nodes")
        self.assertTrue(lift.partition.alive.all(1).any())
        proved, info = search(basis, t, float("inf"), shifted=True, **settings)
        self.assertFalse(proved)
        self.assertGreater(info["projected_out"], 0)

    def test_packed_key_truncation_only_weakens_pruning(self):
        # The two rows agree on bits 0..60, but differ at the highest packed bit.
        columns = torch.arange(70, 0, -1)
        alive = torch.ones(2, 70, dtype=torch.bool)
        alive[1, 61] = False
        projection = OpenProjection(columns, alive, .01)
        plan = projection.compile(columns)
        trial = alive.repeat(2, 1)
        trial[2:, -1] = False
        code = torch.zeros(4, dtype=torch.long)
        for depth, step in plan.items():
            code, allowed = projection.match(trial[:, :depth], code, step)
            self.assertTrue(allowed.all())
        self.assertNotEqual(int(code[0]), int(code[1]))
        # The fallback phase table retains all 70 signs and may prune more.
        active = trial.to(torch.int8).mul(2).sub(1).repeat(33, 1)
        valid, forced = projection.consequences(active)
        self.assertEqual(valid.tolist(), [True, True, False, False] * 33)
        self.assertTrue(torch.equal(forced[valid], active[valid]))

    def test_all_partial_cubes_against_consensus_with_duplicate_live_rows(self):
        # Include ties and a strongly biased majority. A literal is forced
        # only by unanimous agreement among all compatible complete states.
        live = [(1, 1, -1, 1, 1)] * 1021 + [
            (-1, 1, -1, 1, 1), (1, -1, -1, 1, -1), (1, -1, 1, -1, 1),
        ]
        projection = OpenProjection(torch.arange(1, 6), torch.tensor(live) > 0, .01)
        partial = list(product((-1, 0, 1), repeat=5))
        valid, forced = projection.consequences(torch.tensor(partial, dtype=torch.int8))
        patterns = set(live)
        for i, row in enumerate(partial):
            matches = [v for v in patterns if all(a in (0, b) for a, b in zip(row, v))]
            expected = [values[0] if len(set(values)) == 1 else 0 for values in zip(*matches)]
            self.assertEqual(bool(valid[i]), bool(matches))
            self.assertEqual(forced[i].tolist(), expected or [0] * 5)

    def test_counted_consensus_matches_broadcast_for_random_and_empty_batches(self):
        rng = torch.Generator().manual_seed(3874)
        for lanes, rows, width in ((0, 10, 3), (5, 2, 0), (1, 1, 1), (9, 11, 4096),
                                   (517, 48, 39), (31, 1024, 17)):
            alive = torch.rand(rows, width, generator=rng) > .5
            signs = alive.to(torch.int8).mul(2).sub(1)
            active = signs[torch.arange(lanes) % rows]
            active.masked_fill_(torch.rand(lanes, width, generator=rng) < .8, 0)
            active[::3].neg_()
            projection = OpenProjection(torch.arange(1, width + 1), alive, .01)
            valid, forced = projection.consequences(active)
            match = ((active[:, None] == 0) | (active[:, None] == signs)).all(2)
            on = (match[:, :, None] & alive).any(1)
            off = (match[:, :, None] & ~alive).any(1)
            torch.testing.assert_close(valid, match.any(1))
            torch.testing.assert_close(forced, on.to(torch.int8) - off.to(torch.int8))

    def test_screening_then_neuron_and_input_splits_preserve_original_ids(self):
        for rows in ([0, 2], [2]):
            fixture = test_row_climb.TestRowLibrary()
            fixture.setUp()
            bank = fixture.bank
            query = OpenProjection(torch.tensor([1, 2]), torch.tensor([[True, False]]), .01)
            bank.import_residual({2: SimpleNamespace(bank=None, partition=query)}, torch.tensor(rows))
            self.assertEqual(set(bank.partitions), {2} if len(rows) > 1 else {-1})
            box = torch.ones(1, 1)
            root = SubproblemBatch.from_bounds(Bounds(-box, box))
            if len(rows) > 1:
                root = spec_row_lanes(root, torch.tensor(rows))
            layers = torch.full((len(rows), 1), fixture.lid)
            children, _ = split_neurons(root, bank.net, layers, torch.zeros_like(layers), 1)
            grandchildren, parents = split_input(children, torch.zeros(len(children), dtype=torch.long))
            out, kept = bank.before_push(grandchildren, parents)
            expected = sorted([i for i in range(len(children)) if rows[i % len(rows)] != 2
                               or children.split_signs[fixture.lid][i, 0, 0] > 0] * 2)
            self.assertEqual(sorted(kept.tolist()), expected)
            if len(rows) > 1:
                self.assertTrue(torch.equal(out.spec_rows, children.spec_rows[kept]))
            for i, parent in enumerate(kept.tolist()):
                signs = out.split_signs[fixture.lid][i, 0]
                if rows[parent % len(rows)] == 2:
                    self.assertEqual(signs.tolist(), [1., -1.])
                else:
                    self.assertTrue(torch.equal(signs, children.split_signs[fixture.lid][parent, 0]))
