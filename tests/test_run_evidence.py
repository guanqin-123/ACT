"""Check attribution against the real CLI and its separate result file."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from act.config.config import BaBConfig, DualConfig
from tests.test_climb_entry import _write_case
from vnncomp import act_run_instance as runner, run_evidence as ev


class RunEvidenceTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.model, self.spec = _write_case(root, 1/16)
        self.answer = root / "answer.txt"
        self.events = root / "events.jsonl"
        self.args = SimpleNamespace(onnx=str(self.model), output=self.answer, device="cpu", dtype="float32")
        self.enterContext(patch.dict(os.environ, ACT_EVIDENCE_FILE=str(self.events), ACT_RUN_ID="unit"))
        self.enterContext(patch.object(runner.log, "handlers", []))

    def records(self):
        rows = list(map(json.loads, self.events.read_text().splitlines()))
        self.assertTrue(all(r["run_id"] == "unit" for r in rows))
        self.assertEqual([r["event"] for r in rows].count("final"), 1)
        self.assertEqual(rows[-1]["verdict"], self.answer.read_text().splitlines()[0])
        return rows

    def run_cli(self, *opts):
        argv = ["act", str(self.model), str(self.spec), str(self.answer), "25", "--device", "cpu",
                "--fuzzing-seconds", "0", "--config", "climb_tensor", "--climb-relations", "off",
                "--margin", "1", *opts]
        with patch.object(sys, "argv", argv):
            self.assertEqual(runner.main(), 0)
        return self.records()

    def test_unrecognized_then_general_witness(self):
        rows = self.run_cli("--vision-root")
        self.assertTrue(any(r.get("status") == "unrecognized" for r in rows))
        self.assertEqual(rows[-1]["verdict"], "sat")
        self.assertEqual(rows[-1]["replay_status"], "valid")
        self.assertTrue(rows[-1]["candidate_source"].startswith("bab"))
        self.assertTrue(rows[-1]["entered_bab"])
        self.assertEqual(rows[-1]["relation_count"], 0)

    def test_different_certifiers_on_same_switch(self):
        def split(*args):
            return False

        def joint(*args):
            return True

        with patch("vnncomp.split_root.prove_split", split), patch("vnncomp.cora_root.prove_cora", joint):
            rows = self.run_cli("--dense-cover")
        self.assertEqual(self.answer.read_bytes(), b"unsat\n")
        self.assertFalse(rows[-1]["entered_bab"])
        self.assertEqual(rows[-1]["certificate_source"], "joint")
        self.assertEqual(rows[-1]["methods"], ["split", "joint"])

    def test_rejected_candidate_cannot_be_credited_for_proof(self):
        def propose(*args):
            return torch.tensor([[1., 1.]])

        self.spec.write_text(self.spec.read_text().replace("0.000244140625", "10"))
        with patch("vnncomp.power_root.power_candidate", propose):
            rows = self.run_cli("--power-root")
        self.assertEqual(rows[-1]["verdict"], "unsat")
        self.assertEqual(rows[-1]["candidate_source"], "propose")
        self.assertEqual(rows[-1]["replay_status"], "rejected")
        self.assertTrue(rows[-1]["certificate_source"].startswith("bab"))

    def test_deadline_does_not_publish_a_certificate(self):
        final = self.run_cli("--margin", "25", "--vision-root")[-1]
        self.assertEqual(final["verdict"], "unknown")
        self.assertEqual(final["reason"], "deadline")
        self.assertEqual(final["certificate_source"], "unattributed")

    def test_missing_and_mixed_observations(self):
        self.answer.write_text("unsat\n")
        with ev.capture(self.args):
            pass
        self.assertEqual(self.records()[-1]["certificate_source"], "unattributed")
        self.events.unlink()
        with ev.capture(self.args):
            ev.begin_bab(BaBConfig(), DualConfig(), "bab")
            for method in ("root_presolve", "substitution"):
                ev.bound_result(SimpleNamespace(status=SimpleNamespace(name="CERTIFIED"),
                    metadata={"resolved_by": method, "climb_relation_pairs": 2}))
        final = self.records()[-1]
        self.assertEqual(final["certificate_source"], "bab.root_presolve+bab.substitution")
        self.assertEqual(final["relation_count"], 4)
        prior = self.events.read_bytes()
        with ev.capture(self.args):
            ev.attempt("a", "candidate", "proposed")
        self.assertEqual(self.events.read_bytes(), prior)
