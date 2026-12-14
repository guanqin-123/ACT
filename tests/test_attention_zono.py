"""Regression checks of tensor conventions and candidate arithmetic only."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from act.back_end.layer_util import AttentionLayout
from act.back_end.solver import attention_zono
from act.back_end.solver.vision.vit_interval import Ball
from act.back_end.solver.vision import vit_replay
from act.pipeline.verification.torch2act import _LayerGraphBuilder


class LayoutTests(unittest.TestCase):
    def test_index_order_with_opaque_prefix_and_noncontiguous_input(self):
        for t, h, d in [(5, 3, 16), (17, 3, 16), (4, 2, 7)]:
            layout = AttentionLayout(t, h, d)
            for prefix in [(), (2,), (3, 2)]:
                shape = (*prefix, t, h * d)
                x = torch.arange(torch.Size(shape).numel() * 2).reshape(*shape, 2)[..., 0]
                expected = torch.stack(x.split(d, dim=-1), dim=-3)
                self.assertTrue(torch.equal(layout.split(x), expected))
                self.assertTrue(torch.equal(layout.join(expected), x))
                for i in range(h):
                    self.assertTrue(torch.equal(x[..., layout.head_slice(i)], expected[..., i, :, :]))

    def test_bert_projection_matches_head_order(self):
        proj = nn.Linear(6, 6, dtype=torch.float64)
        builder = _LayerGraphBuilder(nn.Identity(), (1, 7, 6))
        for i in range(3):
            params = builder._mha_split_params("query", proj, 1, None, i, 3, 2, (1, 7, 6), (1, 2))
            self.assertTrue(torch.equal(params["weight"], proj.weight[2*i:2*i+2]))
            self.assertTrue(torch.equal(params["bias"], proj.bias[2*i:2*i+2]))
            self.assertEqual(params["seq_len"], 7)

    def test_fail_closed_for_transposed_axes_and_invalid_dimensions(self):
        layout = AttentionLayout(5, 3, 16)
        for call in [lambda: layout.split(torch.zeros(1, 48, 5)),
                     lambda: layout.join(torch.zeros(1, 5, 3, 16)),
                     lambda: layout.head_slice(-1), lambda: layout.head_slice(3),
                     lambda: AttentionLayout(0, 1, 1), lambda: AttentionLayout(2, -1, 1)]:
            with self.assertRaises(ValueError):
                call()


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator(device="cpu").manual_seed(19)

    def tensor(self, *shape):
        return torch.randn(*shape, generator=self.rng, dtype=torch.float64, device="cpu")

    def test_rectangular_attention_no_uncertainty(self):
        q, k, v = self.tensor(1, 2, 3, 4), self.tensor(1, 2, 7, 4), self.tensor(1, 2, 7, 6)
        for scale in [0.125, 0.375, 1.0]:
            for tight in (True, False):
                z = attention_zono.attention(q, k, v, scale=scale, tight=tight)
                expected = torch.softmax(scale * (q[0] @ k[0].mT), dim=-1) @ v[0]
                torch.testing.assert_close(z[0], expected, rtol=0, atol=0)
                self.assertEqual(z[1:].count_nonzero().item(), 0)

    def test_row_sum_cancels_constant_values_with_shared_errors(self):
        q, k = self.tensor(3, 2, 3, 4), self.tensor(3, 2, 7, 4)
        q[1:] *= .05
        k[1:] *= .05
        v = torch.zeros(3, 2, 7, 6, dtype=q.dtype)
        v[0] = self.tensor(2, 1, 6)
        for tight in (True, False):
            z = attention_zono.attention(q, k, v, scale=.5, tight=tight)
            torch.testing.assert_close(z[0], v[0, :, :3], rtol=0, atol=1e-14)
            self.assertLess(float(z[1:].abs().sum()), 1e-12)

    def test_reject_misaligned_inputs_and_invalid_scales(self):
        q, k, v = self.tensor(3, 2, 3, 4), self.tensor(3, 2, 7, 4), self.tensor(3, 2, 7, 6)
        for bad in [k[0], k[:2], k[:, :1], k[:, :, :6], k[..., :3], k.float()]:
            with self.assertRaises(ValueError):
                attention_zono.attention(q, bad, v, scale=.25)
        for bad in [0., -1., float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                attention_zono.attention(q, k, v, scale=bad)

    def test_replay_does_not_call_the_floating_attention_kernel(self):
        inputs = [Ball(self.tensor(2, 1, 5, 3) * .01) for _ in range(3)]
        with (patch.object(attention_zono, "attention", side_effect=AssertionError),
              patch.object(torch, "softmax", side_effect=AssertionError)):
            z, _ = vit_replay._attention(*inputs, True)
        self.assertTrue(torch.isfinite(z.hi).all())
        self.assertTrue((z.lo <= z.hi).all())
