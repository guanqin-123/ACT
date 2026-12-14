"""CLI behavior independent of local experiment plans and benchmark data."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest import TestCase, mock

from act.config.config import ConfigError, build_vnncomp_bab_config
from vnncomp import act_run_instance as runner


class RunnerCLI(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'answer.txt'

    def run_case(self, *options, timeout='100'):
        self.out.write_text('unsat\n')
        argv = ['runner', 'unused.onnx', 'unused.vnnlib', str(self.out), timeout, '--device', 'cpu', *options]
        with mock.patch.object(sys, 'argv', argv), mock.patch.object(runner, 'run_vnncomp_instance') as run:
            self.assertEqual(runner.main(), 0)
            self.assertEqual(self.out.read_text(), 'unknown\n')
            return run.call_args.args[0]


class RunnerContract(RunnerCLI):
    def test_auto_and_optimized_tiers(self):
        self.assertEqual(self.run_case().solver_tier, 'auto')
        for option in ('--substitute', '--phase-cuts', '--multi-dual', '--screen-rows'):
            with self.subTest(option=option):
                args = self.run_case(option)
                self.assertEqual(args.solver_tier,'dual_alpha_eta')
                self.assertEqual(args.input_split_dims, 0)

    def test_invalid_combinations_clear_stale_result(self):
        for options in [('--column-cuts',), ('--pattern-pivot',), ('--expand-cuts',),
                        ('--substitute', '--solver-tier', 'dual'),
                        ('--substitute', '--input-split-dims', '10')]:
            with self.subTest(options=options), mock.patch('sys.stderr'), self.assertRaises(SystemExit):
                self.run_case(*options)
            self.assertEqual(self.out.read_text(), 'unknown\n')
        with mock.patch('sys.stderr'), self.assertRaises(SystemExit):
            self.run_case(timeout='120')
        self.assertEqual(self.out.read_text(), 'unknown\n')

    def test_reject_random_row_before_search(self):
        cfg,_ = build_vnncomp_bab_config('babsr')
        with self.assertRaisesRegex(ConfigError, "top-k"):
            replace(cfg, spec_row_lanes=True, climb_by_row=True, bounding='random', top_k=0)
