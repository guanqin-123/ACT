"""CPU tests of the certificate gate and runner routing. Mocks test control flow only."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from vnncomp import act_run_instance as runner
from vnncomp import vision_root as root


def box(size=32, varying=1):
    lo = np.zeros((1, 3, size, size), dtype=np.float64)
    hi = lo.copy()
    hi.flat[:varying] = .1
    return lo, hi, 0, list(range(1, 10)) if size == 32 else [1]


class VisionRootTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "pgd_2_3_16.onnx"
        self.model.write_bytes(b"test model")
        self.spec = Path(tmp.name) / "input.vnnlib"
        self.spec.write_text("(vnnlib-version <2.0>)\n(invalid)")
        self.sha = sha256(self.model.read_bytes()).hexdigest()
        self.deadline = time.monotonic() + 60.

    def run_check(self):
        return root.try_vision_root(self.model, self.spec, "cpu", self.deadline)

    def test_unrecognized_model_does_not_enter_image_solver(self):
        with patch.object(root, "parse_vision") as parser:
            self.assertIsNone(self.run_check())
            parser.assert_not_called()

    def test_known_model_invalid_box_fails_closed(self):
        with (patch.object(root, "VIT_SHAS", {self.sha}),
              patch.object(root, "VisionTransformer") as net):
            self.assertEqual(self.run_check(), "unknown")  # real strict parser
            for bad in (box(224), (*box()[:3], [1]), (*box()[:3], [1]*9)):
                with patch.object(root, "parse_vision", return_value=bad):
                    self.assertEqual(self.run_check(), "unknown")
            for value in (np.nan, np.inf, -1.):
                bad = box()
                bad[1].flat[0] = value
                with patch.object(root, "parse_vision", return_value=bad):
                    self.assertEqual(self.run_check(), "unknown")
            net.assert_not_called()

    def test_require_explicit_certificate_and_all_nine_strict_finite_margins(self):
        with (patch.object(root, "VIT_SHAS", {self.sha}),
              patch.object(root, "parse_vision", return_value=box()),
              patch.object(root, "load_vit"),
              patch.object(root, "VisionTransformer") as constructor):
            net = constructor.return_value
            net.digest = self.sha
            positive = torch.ones(9, dtype=torch.float64)
            for stats in ({}, {"certified": False}, {"certified": 1}, {"certified": "True"}):
                net.certify.return_value = (positive, stats)
                self.assertEqual(self.run_check(), "unknown")
            cert = {"certified": True}
            for bad in (positive[:8], positive.float(), positive.reshape(3, 3)):
                net.certify.return_value = (bad, cert)
                self.assertEqual(self.run_check(), "unknown")
            for value in (torch.nan, torch.inf, -torch.inf, 0., -1., 1e-5):
                bounds = positive.clone()
                bounds[8] = value
                net.certify.return_value = (bounds, cert)
                self.assertEqual(self.run_check(), "unknown")
            net.certify.return_value = (positive, cert)
            self.assertEqual(self.run_check(), "unsat")
            lo, hi, label, rivals = net.certify.call_args.args
            self.assertEqual((lo.dtype, hi.dtype), (torch.float64, torch.float64))
            self.assertEqual((label, rivals), (0, list(range(1, 10))))
            self.assertEqual(net.certify.call_args.kwargs, dict(deadline=self.deadline))
            net.digest = "wrong graph"
            self.assertEqual(self.run_check(), "unknown")

    def test_late_certificate_and_solver_failure(self):
        with (patch.object(root, "VIT_SHAS", {self.sha}),
              patch.object(root, "parse_vision", return_value=box()),
              patch.object(root, "load_vit"),
              patch.object(root, "VisionTransformer") as constructor,
              patch.object(root, "time") as clock):
            net = constructor.return_value
            net.digest = self.sha
            clock.monotonic.return_value = self.deadline - 1.

            def late(*args, **kwargs):
                clock.monotonic.return_value = self.deadline
                return torch.ones(9, dtype=torch.float64), {"certified": True}

            net.certify.side_effect = late
            self.assertEqual(self.run_check(), "unknown")
            self.assertEqual(self.run_check(), "unknown")
            net.certify.assert_called_once()
            clock.monotonic.return_value = self.deadline - 1.
            net.certify.side_effect = RuntimeError("solver failure")
            self.assertEqual(self.run_check(), "unknown")

    def test_vgg_diagnostic_only_and_sparse_only(self):
        with (patch.object(root, "VGG_SHA", self.sha),
              patch.object(root, "parse_vision") as parser,
              patch.object(root, "load_vgg") as load,
              patch.object(root, "bound") as bound):
            parser.return_value = box(224, 2049)
            self.assertEqual(self.run_check(), "unknown")
            load.assert_not_called()
            parser.return_value = box(224, 1)
            bound.return_value = dict(lower=7., upper=8.)
            self.assertEqual(self.run_check(), "unknown")
            self.assertEqual(bound.call_args.kwargs, dict(max_generators=2048, chunk_size=32))
            self.assertEqual(load.call_args.kwargs["dtype"], torch.float64)

    def test_runner_keeps_default_and_only_falls_through_on_unrecognized_models(self):
        args = SimpleNamespace(onnx=str(self.model), vnnlib=str(self.spec), device="cpu",
                               dtype="float32", timeout=60., margin=1.,
                               output=self.model.parent / "answer.txt")
        with (patch("act.util.device_manager.initialize_device"),
              patch.object(root, "try_vision_root") as check,
              patch("act.front_end.vnnlib_loader.data_model_loader.load_vnncomp_instance",
                    side_effect=RuntimeError("ordinary pipeline")) as load):
            with self.assertRaisesRegex(RuntimeError, "ordinary pipeline"):
                runner.run_vnncomp_instance(args)
            check.assert_not_called()
            args.vision_root = True
            check.return_value = None
            with self.assertRaisesRegex(RuntimeError, "ordinary pipeline"):
                runner.run_vnncomp_instance(args)
            for verdict in ("unknown", "unsat"):
                check.return_value = verdict
                runner.run_vnncomp_instance(args)
                self.assertEqual(args.output.read_text().strip(), verdict)
            args.margin = args.timeout
            runner.run_vnncomp_instance(args)
            self.assertEqual(args.output.read_text().strip(), "unknown")
            self.assertEqual(load.call_count, 2)


if __name__ == "__main__":
    unittest.main()
