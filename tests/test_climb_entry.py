"""Exercise CLIMB relation admission through the full competition entry point."""

from decimal import Decimal
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from onnx import TensorProto, checker, helper, save

from vnncomp.onnx_replay import replay


_DECLS = (("X", "float32", (1, 2)), ("Y", "float32", (1, 1)))
_UPPER = Decimal.from_float(1 + 1048579 * 2**-23)
_LIMIT = Decimal.from_float(2**-12)


def _write_case(root: Path, a: float) -> tuple[Path, Path]:
    """Preserve the two Dense rows so cancellation occurs at the same operation."""
    model, spec = root / "dense.onnx", root / "unsafe.vnnlib"
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1])
    weights = [
        helper.make_tensor("W", TensorProto.FLOAT, [2, 2], [16384, a, 0, a]),
        helper.make_tensor("b", TensorProto.FLOAT, [2], [-16384 - 17*a/16, -17*a/16 + 2**-11]),
        helper.make_tensor("C", TensorProto.FLOAT, [1, 2], [-1, 1]),
        helper.make_tensor("c", TensorProto.FLOAT, [1], [0]),
    ]
    ops = [
        helper.make_node("Gemm", ["X", "W", "b"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["r"]),
        helper.make_node("Gemm", ["r", "C", "c"], ["Y"], transB=1),
    ]
    network = helper.make_model(helper.make_graph(ops, "dense", [x], [y], weights),
                                opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    checker.check_model(network)
    save(network, model)
    spec.write_text(f"""(vnnlib-version <2.0>)
(declare-network N
    (declare-input X float32 [1,2])
    (declare-output Y float32 [1,1])
)
(assert (>= X[0,0] 1))
(assert (<= X[0,0] {_UPPER}))
(assert (>= X[0,1] 1))
(assert (<= X[0,1] {_UPPER}))
(assert (> Y[0,0] {_LIMIT}))
""")
    return model, spec


class ClimbEntryTests(unittest.TestCase):
    def test_unsafe_dense_ordering(self):
        runner = Path(__file__).resolve().parents[1] / "vnncomp" / "act_run_instance.py"
        # The second case previously admitted an unsound core even when the
        # final answer was SAT. Check the actual relation path in both cases.
        for a, mode in ((1/16, "cores+bound"), (1, "cores")):
            with self.subTest(a=a, mode=mode), TemporaryDirectory() as directory:
                root = Path(directory)
                model, spec = _write_case(root, a)
                answer = root / "answer.txt"
                proc = subprocess.run(
                    [sys.executable, "-B", "-E", "-s", str(runner), str(model), str(spec),
                     str(answer), "25", "--device", "cpu", "--dtype", "float32",
                     "--max-batch-size", "4", "--config", "climb_tensor",
                     "--climb-relations", mode, "--fuzzing-seconds", "0",
                     "--profile-search", "--margin", "1"],
                    cwd=root, capture_output=True, text=True, timeout=30,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                             OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                records = [json.loads(line.removeprefix("[profile-json] "))
                           for line in proc.stderr.splitlines() if line.startswith("[profile-json] ")]
                self.assertEqual(len(records), 1, proc.stderr)
                stats = records[0]
                self.assertEqual(stats["climb_relation_sample_ordered"], 1)
                self.assertEqual(stats["climb_relation_pairs"], 0)
                self.assertEqual(stats["climb_relation_cores"], 0)
                self.assertIn("status=FALSIFIED", proc.stderr)
                valid, detail = replay(model, spec, answer, _DECLS)
                self.assertTrue(valid, detail)
                # Also verify the submitted input in exact real arithmetic.
                x, y = map(Fraction, answer.read_text().splitlines()[2:4])
                common = Fraction(a) * (y - Fraction(17, 16))
                z0, z1 = 16384 * (x - 1) + common, common + Fraction(1, 2048)
                self.assertGreater(max(0, z1) - max(0, z0), Fraction(_LIMIT))
