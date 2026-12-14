"""Strict CPU witness validation, including float32 endpoints and mixed formulas."""

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import onnx
import torch

from vnncomp.onnx_replay import exact_assignment, inside_box, original_forward, replay
from vnncomp.witness_check import PropertyError, check_witness, original_property

DECLS = (("X", "float32", (1, 1)), ("Y", "float32", (1, 1)))
HEADER = """(vnnlib-version <2.0>)
(declare-network N (declare-input X float32 [1, 1]) (declare-output Y float32 [1, 1]))
"""
BOX = "(assert (and (>= X[0,0] 0) (<= X[0,0] 1)))\n"


class WitnessChecks(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.spec, self.model, self.answer = (Path(directory.name) / name for name in
                                             ("p.vnnlib", "model.onnx", "answer.txt"))
        # An ONNX model with a single static axis. Only singleton differences
        # between these ONNX and VNN-LIB shapes may be ignored.
        helper = onnx.helper
        x, y = (helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1]) for name in "XY")
        graph = helper.make_graph([helper.make_node("Mul", ["X", "X"], ["Y"])], "square", [x], [y])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                                    ir_version=9), self.model)

    def assignment(self, x, y):
        self.answer.write_text(f"sat\nX float32 [1,1]\n{x}\nY float32 [1,1]\n{y}\n")

    def test_decimal_corrects_even_when_float64_conceals_excess(self):
        # The next larger decimal than this exact float32, at 27 decimal places.
        minimum = "0.100000001490116119384765626"
        self.spec.write_text(HEADER + f"(assert (<= {minimum} X[0,0]))\n"
                             "(assert (<= X[0,0] 1))\n(assert (>= Y[0,0] 0))")
        x = torch.tensor([0.1], dtype=torch.float32)
        self.assertEqual(float(minimum), x.item())
        self.assertLess(Decimal.from_float(x.item()), Decimal(minimum))
        fixed = inside_box(x, self.spec, DECLS)
        self.assertEqual(fixed.item(), torch.nextafter(x, torch.ones_like(x)).item())
        forward = original_forward(self.model, DECLS)
        exact_assignment(self.answer, DECLS, fixed, forward(fixed))
        lines = self.answer.read_text().splitlines()
        self.assertEqual(Decimal(lines[2]), Decimal.from_float(fixed.item()))
        self.assertEqual(Decimal(lines[4]), Decimal.from_float(forward(fixed).item()))
        valid, detail = replay(self.model, self.spec, self.answer, DECLS)
        self.assertTrue(valid, detail)
        self.assignment(minimum, float(forward(x).item()))
        self.assertFalse(replay(self.model, self.spec, self.answer, DECLS)[0])

    def test_fixed_nonrepresentable_real_never_published(self):
        for bounds in ("(assert (= X[0,0] 0.1))", "(assert (== X[0,0] 0.1))",
                       "(assert (>= X[0,0] 0.1)) (assert (<= X[0,0] 0.1))"):
            with self.subTest(bounds=bounds):
                self.spec.write_text(HEADER + bounds + "\n(assert (>= Y[0,0] 0))")
                self.assignment("0.1", "0.01")
                self.assertFalse(check_witness(self.answer, self.spec, *DECLS, torch.square)[0])
                with self.assertRaisesRegex(ValueError, "no representable"):
                    inside_box(torch.tensor([0.1]), self.spec, DECLS)

    def test_serialized_excess_or_different_predicted_output(self):
        self.spec.write_text(HEADER + BOX + "(assert (>= Y[0,0] 0))")
        self.assignment("1.000000000000000000001", 1)
        self.assertFalse(check_witness(self.answer, self.spec, *DECLS, torch.square)[0])
        self.assignment(1, 0)
        self.assertFalse(replay(self.model, self.spec, self.answer, DECLS)[0])
        for bad in (torch.tensor([float("nan")]), torch.tensor([1.05]), torch.tensor([0., 1.])):
            with self.assertRaises(ValueError):
                inside_box(bad, self.spec, DECLS)

    def test_all_mixed_polynomial_assertions_use_exact_rationals(self):
        self.assignment("0.5", "0.25")
        relation = ("(assert (or (!= Y[0,0] 0.25) (and (> X[0,0] 0) "
                    "(== (* X[0,0] X[0,0]) Y[0,0]) "
                    "(>= (+ (* X[0,0] 0.1) (- Y[0,0])) -0.2))))")
        self.spec.write_text(HEADER + BOX + relation)
        self.assertTrue(replay(self.model, self.spec, self.answer, DECLS)[0])
        for bad in ("(assert (> Y[0,0] 0.25))",
                    "(assert (>= Y[0,0] 0.250000000000000000000001))",
                    "(assert (or (>= Y[0,0] 0) (unknown X[0,0])))",
                    "(assert (>= (* X[0,0] X[0,0]) 0.26))"):
            with self.subTest(bad=bad):
                self.spec.write_text(HEADER + BOX + relation + "\n" + bad)
                self.assertFalse(replay(self.model, self.spec, self.answer, DECLS)[0])
        # This decimal rounds to 0.5, but gives a different exact product.
        self.spec.write_text(HEADER + BOX + relation)
        self.assignment("0.500000000000000000001", "0.25")
        self.assertFalse(replay(self.model, self.spec, self.answer, DECLS)[0])

    def test_conditional_input_bounds_are_never_globally_projected(self):
        self.spec.write_text(HEADER + BOX +
                             "(assert (or (and (<= X[0,0] 0.25) (>= Y[0,0] 0.5)) "
                             "(and (>= X[0,0] 0.75) (>= Y[0,0] 0.5))))")
        self.assertEqual(inside_box(torch.tensor([0.5]), self.spec, DECLS).item(), 0.5)
        self.assignment("0.5", "0.25")
        self.assertFalse(replay(self.model, self.spec, self.answer, DECLS)[0])
        self.assignment("1", "1")
        self.assertTrue(replay(self.model, self.spec, self.answer, DECLS)[0])

    def test_header_mismatch_or_additional_network_rejected(self):
        for header in (HEADER.replace("input X", "input Z"), HEADER + HEADER):
            with self.assertRaises(PropertyError):
                original_property(header + BOX + "(assert (>= Y[0,0] 0))", *DECLS)
        with self.assertRaises(ValueError):
            original_forward(self.model, (("X", "float32", (2,)), DECLS[1]))


if __name__ == "__main__":
    unittest.main()
