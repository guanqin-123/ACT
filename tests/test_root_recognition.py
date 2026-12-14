"""Check adapter recognition independently from final competition results."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from vnncomp import paired_root, run_evidence, scalar_cnn_root, vision_root


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.model = root / "model.onnx"
        self.model.write_bytes(b"test graph")
        self.spec = root / "spec.vnnlib"
        self.spec.write_text("not a supported image property")
        self.output = root / "answer.txt"
        self.output.write_text("unknown\n")
        self.args = SimpleNamespace(onnx=self.model, output=self.output, device="cpu", dtype="float32")
        self.events = root / "events.jsonl"
        self.enterContext(patch.dict(os.environ, ACT_EVIDENCE_FILE=str(self.events), ACT_RUN_ID="one"))
        self.deadline = monotonic() + 30.

    def attempts(self):
        records = [json.loads(line) for line in self.events.read_text().splitlines()]
        self.assertTrue(all(record["run_id"] == "one" for record in records))
        self.assertEqual(self.output.read_text(), "unknown\n")
        return [(r["method"], r["stage"], r["status"]) for r in records if r["event"] == "attempt"]

    def call(self, fn, **kwargs):
        return run_evidence.root_call(fn, self.model, self.spec, "cpu", self.deadline,
                                      until=self.deadline, **kwargs)

    def test_unlisted_graph_and_known_graph_with_invalid_property(self):
        digest = sha256(self.model.read_bytes()).hexdigest()
        with run_evidence.capture(self.args):
            self.assertIsNone(self.call(vision_root.try_vision_root, outcome="status"))
            with patch.object(vision_root, "VIT_SHAS", {digest}):
                self.assertEqual(self.call(vision_root.try_vision_root, outcome="status"), "unknown")
        self.assertEqual([(stage, status) for _, stage, status in self.attempts() if stage != "root"],
                         [("recognition", "unrecognized"), ("recognition", "recognized"),
                          ("adapter", "failed")])

    def test_recognized_affine_graph_with_open_box(self):
        with (run_evidence.capture(self.args),
              patch.object(scalar_cnn_root, "load_scalar_cnn", return_value=()),
              patch.object(scalar_cnn_root, "excludes", return_value=False)):
            self.assertFalse(self.call(scalar_cnn_root.prove_scalar_cnn))
        attempts = self.attempts()
        self.assertIn(("prove_scalar_cnn", "recognition", "recognized"), attempts)
        self.assertIn(("prove_scalar_cnn", "root", "inconclusive"), attempts)
        self.assertFalse(any(stage == "certificate" for _, stage, _ in attempts))

    def test_paired_proposal_survives_transfer_to_external_checker(self):
        class Transfer(Exception):
            pass

        with (run_evidence.capture(self.args), patch.object(paired_root, "read_query"),
              patch.object(paired_root, "read_pair"),
              patch.object(paired_root, "paired_candidate", return_value=torch.zeros(5)),
              self.assertRaises(Transfer)):
            self.call(paired_root.prove_paired, on_candidate=Mock(side_effect=Transfer))
        attempts = self.attempts()
        self.assertIn(("prove_paired", "candidate", "proposed"), attempts)
        self.assertNotIn(("prove_paired", "adapter", "failed"), attempts)
        self.assertFalse(any(stage in {"witness", "certificate"} for _, stage, _ in attempts))
