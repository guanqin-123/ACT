"""Scope, sparse shortlist collisions and state alignment for row-local proofs."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from act.back_end.bab.bab import verify_bab_batched
from act.back_end.bab.climb import ClimbSession, CoreProof, CoreSource
from act.back_end.bab.node import SubproblemBatch
from act.back_end.bab.row_climb import RowClimb, restrict_children
from act.back_end.bab.soundness_regressions import _configs, _dense, _net, _RELU
from act.back_end.core import Bounds
from act.back_end.layer_schema import LayerKind
from act.back_end.net_factory import _lt_assert_top1, _lt_input
from act.back_end.solver.solver_base import BatchLPSolution, SolveStatus
from act.back_end.solver.solver_dual import DualBatchResult
from act.back_end.solver.solver_torchlp import TorchLPSolver
from act.util.device_manager import initialize_device
from act.util.stats import VerifyStatus


def _counts():
    return dict(probe_proofs=0, probe_forced=0, probe_pruned=0)


class TestProbes(unittest.TestCase):
    def setUp(self):
        self.net = SimpleNamespace(by_id={
            lid: SimpleNamespace(kind=LayerKind.RELU, out_vars=range(width))
            for lid, width in ((2, 7), (5, 5))
        })

    def test_sparse_updates_vs_literal_enumeration(self):
        rng = torch.Generator().manual_seed(548)
        for _ in range(24):
            n, slots = 8, 12
            # Primary and intercept shortlists may contain the same neuron,
            # even if they certified opposite child phases.
            layers = torch.randint(2, (n, slots), generator=rng) * 3 + 2
            cols = torch.randint(5, (n, slots), generator=rng)
            proofs = torch.rand(n, slots, 2, generator=rng) < .18
            parents = torch.randperm(2 * n, generator=rng) % n
            box = torch.ones(2 * n, 2)
            batch = SubproblemBatch.from_bounds(Bounds(-box, box))
            batch.node_id = torch.arange(2 * n)
            first = torch.randint(-1, 2, (2 * n, 1, 7), generator=rng).float()
            batch.split_signs = {2: first.expand(-1, 3, -1)}
            expected = {2: batch.split_signs[2].clone(), 5: torch.zeros(2 * n, 3, 5)}
            keep = []
            for i, parent in enumerate(parents):
                for slot, direction in torch.nonzero(proofs[parent]).tolist():
                    lid, neuron = int(layers[parent, slot]), int(cols[parent, slot])
                    forbidden = 1 if direction == 0 else -1
                    if expected[lid][i, 0, neuron] == forbidden:
                        break
                    expected[lid][i, :, neuron] = -forbidden
                else:
                    keep.append(i)
            counts = _counts()
            out, kept = restrict_children(self.net, batch, parents, (layers, cols, proofs), counts)
            self.assertEqual(counts["probe_proofs"], int(proofs.sum()))
            self.assertEqual(counts["probe_pruned"], len(parents) - len(keep))
            self.assertTrue(torch.equal(kept, parents[keep]))
            if not keep:
                self.assertIsNone(out)
                continue
            self.assertEqual(out.node_id.tolist(), keep)
            self.assertEqual(set(batch.split_signs), {2})
            self.assertTrue(torch.equal(batch.split_signs[2], first.expand(-1, 3, -1)))
            for lid in expected:
                self.assertTrue(torch.equal(out.split_signs[lid], expected[lid][keep]))

    def test_duplicate_proofs_and_no_extra_warm_gather(self):
        box = torch.ones(2, 2)
        batch = SubproblemBatch.from_bounds(Bounds(-box, box))
        batch.incremental_alpha = {2: torch.ones(2, 1, 7)}
        parents = torch.tensor([0, 0])
        layers, cols = torch.tensor([[2, 2]]), torch.tensor([[3, 3]])
        proofs = torch.tensor([[[True, False], [True, False]]])
        counts = _counts()
        out, kept = restrict_children(self.net, batch, parents, (layers, cols, proofs), counts)
        self.assertIs(out.incremental_alpha, batch.incremental_alpha)
        self.assertIsNone(batch.split_signs)
        self.assertEqual(counts, dict(probe_proofs=2, probe_pruned=0, probe_forced=2))
        self.assertEqual(out.split_signs[2][:, 0, 3].tolist(), [-1., -1.])
        proofs[0, 1] = torch.tensor([False, True])
        counts = _counts()
        out, kept = restrict_children(self.net, batch, parents, (layers, cols, proofs), counts)
        self.assertIsNone(out)
        self.assertEqual(len(kept), 0)
        self.assertEqual(counts, dict(probe_proofs=2, probe_pruned=2, probe_forced=0))


class TestRowLibrary(unittest.TestCase):
    def setUp(self):
        initialize_device("cpu", "float32")
        net = _net("scoped", _lt_input([1, 1], -1., 1.) + [
            _dense([[1.], [-1.]], [0., 0.]), _RELU,
            _dense([[1., 0.], [0., 1.], [0., 0.], [0., 0.]], [0.] * 4),
            _lt_assert_top1(0),
        ])
        cfg, dual = _configs("babsr")
        self.bank = RowClimb(replace(cfg, spec_row_lanes=True, climb_by_row=True),
                             net, net.layers[-1].params["kind"], dual)
        self.lid = next(layer.id for layer in net.layers if layer.kind == LayerKind.RELU)

    def test_screened_root_with_substitution_and_row_replay(self):
        # ReLU(x + 1/8) + .05 strictly dominates ReLU(x - 1/8). Include
        # an easy middle rival to check the original row IDs after screening.
        # Limit substitution to one split so eight rows reach the child solver.
        net = _net("screened_replay", _lt_input([1, 1], -1., 1.) + [
            _dense([[1.], [1.]], [.125, -.125]), _RELU,
            _dense([[1., 0.], [0., 1.], [0., 0.]] + [[0., 1.]] * 7,
                   [.05, 0., -1.] + [0.] * 7),
            _lt_assert_top1(0),
        ])
        cfg, dual = _configs("babsr")
        cfg = replace(cfg, branching_method="kfsb", spec_row_lanes=True,
                      screen_rows=True, substitute=True, phase_lp=True, interval_root=True,
                      multi_bounds=True, multi_dual=True, phase_cuts=True, climb_probes=True,
                      climb_by_row=True, kfsb_top2=True, kfsb_compact=True, child_policy="adaptive",
                      profile_search=True, substitution_candidates=1, intermediate_refine_iters=0,
                      child_n_iters=2)
        result = verify_bab_batched(net, TorchLPSolver, cfg, max_batch_size=32, time_budget_s=10.,
                                    dual_config=replace(dual, n_iters=2))
        self.assertEqual(result.status, VerifyStatus.CERTIFIED)
        info = result.metadata
        profile = info["search_profile"]
        expected = [0, 2, 3, 4, 5, 6, 7, 8]
        self.assertIn("phase_lp", profile)
        self.assertEqual(profile["root_open_rows"], expected)
        self.assertEqual([r["row"] for r in profile["substitution"]], expected)
        self.assertEqual(info["row_climb_libraries"], len(expected))
        self.assertGreater(info["row_climb_cores"], 0)
        self.assertGreater(info["child_lanes"]["shared"], 0)
        self.assertGreater(info["multi_dual_rows"], 0)
        self.assertGreater(info["multi_bound_tightenings"], 0)
        self.assertTrue(cfg.screen_rows and cfg.substitute and cfg.climb_by_row)
        self.assertFalse(cfg.climb_enabled)

    def test_mixed_provenance_and_new_sign_layer(self):
        bank = self.bank
        for key, phase in ((1, 1), (2, -1)):
            session = ClimbSession.from_config(bank.config, bank.net, bank.kind, bank.dual)
            bank.sessions[key] = session
            literal = session.codec.encode(self.lid, 1, phase)
            session.learn_cores(CoreProof(torch.tensor([[literal]]), CoreSource.FORWARD))
        box = torch.ones(5, 1)
        batch = SubproblemBatch.from_bounds(Bounds(-box, box))
        batch.spec_rows = torch.tensor([[1], [0], [2], [0], [1]])
        batch.decision_literals = torch.zeros(5, 2, dtype=torch.long)
        batch.node_id = torch.arange(5)
        batch.warm_state_present = torch.tensor([True, False, True, True, False])
        batch.incremental_alpha = {self.lid: torch.arange(10).view(5, 1, 2).float()}
        batch.incremental_lambda = torch.arange(15).view(5, 1, 3).float()
        out, kept = bank.restrict(batch)
        self.assertEqual(kept.tolist(), [0, 4, 1, 3, 2])
        self.assertEqual(out.split_signs[self.lid][:, 0, 1].tolist(), [-1, -1, 0, 0, 1])
        self.assertIsNone(batch.split_signs)
        for name in ("spec_rows", "decision_literals", "node_id", "warm_state_present", "incremental_lambda"):
            self.assertTrue(torch.equal(getattr(out, name), getattr(batch, name)[kept]))
        self.assertTrue(torch.equal(out.incremental_alpha[self.lid], batch.incremental_alpha[self.lid][kept]))
        inactive = batch.select(torch.tensor([1, 3]))
        self.assertIs(bank.restrict(inactive)[0], inactive)

    def test_input_split_cannot_seed_global_core(self):
        batch = SubproblemBatch.from_bounds(Bounds(torch.tensor([[-.5], [-1.]]), torch.ones(2, 1)))
        batch.split_signs = {self.lid: torch.tensor([[[1., 0.]], [[0., -1.]]])}
        batch.spec_rows = torch.tensor([[1], [2]])
        # Simulate two forward proofs, the first valid only on a proper
        # sub-box. Only the second is admissible for its entire query.
        sol = BatchLPSolution((SolveStatus.UNSAT,) * 2, batch.lb, torch.zeros(2))
        result = DualBatchResult(sol, torch.zeros(2), torch.zeros(2),
                                 forward_only_certified=torch.ones(2, dtype=torch.bool),
                                 base_reference_bounds={self.lid: Bounds(-torch.ones(2, 2), torch.ones(2, 2))})
        self.bank.learn(batch, result)
        self.assertEqual(self.bank.sessions[1].library.core_count, 0)
        self.assertEqual(self.bank.sessions[2].library.core_count, 1)

    def test_deletion_replay_uses_unconditional_box(self):
        batch = SubproblemBatch.from_bounds(Bounds(-torch.ones(1, 1), torch.ones(1, 1)))
        batch.split_signs = {self.lid: torch.tensor([[[1., 0.]]])}
        sol = BatchLPSolution((SolveStatus.UNSAT,), batch.lb, torch.zeros(1))
        base = {self.lid: Bounds(-torch.ones(1, 2), torch.ones(1, 2))}
        projected = {self.lid: Bounds(torch.zeros(1, 2), torch.ones(1, 2))}
        result = DualBatchResult(sol, torch.zeros(1), torch.zeros(1), c_rows=torch.ones(1, 4),
                                 thresholds=torch.zeros(1, 1), m_specs=1,
                                 base_reference_bounds=base, reference_bounds=projected)
        with patch("act.back_end.bab.climb.certificate_replay", return_value=None) as replay:
            self.bank.learn(batch, replace(result, base_reference_bounds=None))
            replay.assert_not_called()
            self.bank.learn(batch, result)
            replay.assert_called_once()
            for key in ("reference_bounds", "base_reference_bounds"):
                self.assertTrue(torch.equal(replay.call_args.kwargs[key][self.lid].lb, base[self.lid].lb))
        self.assertEqual(self.bank.sessions[-1].library.core_count, 0)


if __name__ == "__main__":
    unittest.main()
