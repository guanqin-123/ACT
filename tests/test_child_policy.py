"""Wave scheduling is independent of the objective layout and trace consumer."""
from dataclasses import replace
import unittest

import torch

from act.back_end.bab.bab import verify_bab_batched
from act.back_end.bab.child_policy import ChildPolicy
from act.back_end.bab.climb_ab import _BoundTrace
from act.back_end.bab.soundness_regressions import _net
from act.back_end.net_factory import _lt_spec_climb_running
from act.back_end.solver.solver_dual import DualSolver
from act.config.config import BaBConfig, DualConfig, build_vnncomp_bab_config, load_bab_preset
from act.util.device_manager import initialize_device


class WaveTests(unittest.TestCase):
    def setUp(self):
        initialize_device("cpu", "float64")

    def test_schedule_and_limits(self):
        p = ChildPolicy("adaptive")
        self.assertIsNone(p.select(32, has_root=False, split=True))
        p.seed({7: torch.ones(1, 4)})
        self.assertIsNone(p.select(32, has_root=True, split=True))
        self.assertIsNone(p.select(32, has_root=False, split=False))
        self.assertEqual(p.select(15, has_root=False, split=True), "full")
        for expected in ["shared", "eta", "full", "full", "full", "shared"]:
            stage = p.select(16, has_root=False, split=True)
            self.assertEqual(stage, expected)
            p.observe(stage, 16, 7)
        p.observe("eta", 16, 8)
        self.assertEqual(p.stage, "shared")
        self.assertEqual(p.lanes, {"shared": 32, "eta": 32, "full": 48})

    def test_per_lane_slopes_and_eta_limit(self):
        p = ChildPolicy("adaptive")
        p.seed({7: torch.tensor([[[-1.], [.75], [2.]]], requires_grad=True)})
        cfg, dual = build_vnncomp_bab_config("babsr", solver_tier="dual_alpha_eta")
        cfg = replace(cfg, child_policy="adaptive", child_n_iters=0)
        rows = torch.tensor([[1, 0], [2, 1]])
        shared, fixed = p.bounds.settings("shared", cfg, dual, rows, 2)
        self.assertIs(shared, cfg)
        self.assertEqual(fixed[7].flatten().tolist(), [.75, 0., 1., .75])
        self.assertFalse(fixed[7].requires_grad)
        eta, fixed = p.bounds.settings("eta", cfg, replace(dual, n_iters=9), rows, 2)
        self.assertIsNone(fixed)
        self.assertTrue(eta.eta_only_children)
        self.assertEqual(eta.child_n_iters, 2)
        self.assertEqual(cfg.child_n_iters, 0)

    def test_trace_observer_and_disabled(self):
        options = BaBConfig(**load_bab_preset("climb_plain"))
        def verify(trace=None, observer=None):
            torch.manual_seed(42)
            net = _net("trace", _lt_spec_climb_running()["layers"])
            return verify_bab_batched(net, DualSolver, options, max_batch_size=4,
                time_budget_s=15., dual_config=DualConfig(n_iters=5), trace=trace, bound_observer=observer)

        plain = []
        combined = _BoundTrace()
        expected = verify()
        self.assertEqual(verify(plain).status, expected.status)
        actual = verify(combined, combined)
        self.assertEqual(actual.status, expected.status)
        self.assertTrue(plain)
        keys = ("K", "branched", "pruned_unsat")
        self.assertEqual([[row[k] for k in keys] for row in plain],
                         [[row[k] for k in keys] for row in combined])
        self.assertNotIn("evaluated_lower_bounds", plain[0])
        self.assertIsNotNone(combined.summary(actual)["root_lower_bound"])

    def test_unbounded_and_empty_observations(self):
        t = _BoundTrace()
        self.assertIsNone(t.summary(None)["root_lower_bound"])
        t.root(torch.tensor([-1.]))
        t.wave(None, None, None, None, .25)
        t.append({"K": 0})
        self.assertEqual(t[0]["global_lower_bound"], .25)
        self.assertEqual(t[0]["evaluated_lower_bounds"], [])
        with self.assertRaises(ValueError):
            t.wave(None, torch.ones(1), None, None, None)
        t.wave(torch.ones(1), torch.ones(1), torch.ones(1), [True], None)
        with self.assertRaises(ValueError):
            t.append({"K": 2})
