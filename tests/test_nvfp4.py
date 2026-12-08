"""Check quantized projections and their layouts against independently unpacked E2M1 values."""

from contextlib import ExitStack
from importlib.util import find_spec
import os
import unittest

import torch
import torch.nn.functional as F

from gb10infer.nvfp4 import NVFP4A16Weight, NVFP4A4Weight, global_scale


def unpack_fp4(packed, blocks, scale):
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                          device=packed.device)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long().flatten(-2)
    return levels[codes] * blocks.float().repeat_interleave(16, dim=-1) * scale


def rounded_fp4(x, scale=None):
    from vllm._custom_ops import scaled_fp4_quant
    if scale is None:
        scale = global_scale(x)
    packed, blocks = scaled_fp4_quant(x, scale.reciprocal(), is_sf_swizzled_layout=False)
    return unpack_fp4(packed, blocks, scale)


@unittest.skipUnless(find_spec("vllm") and torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1),
                     "NVFP4 benchmark image on GB10 required")
class NVFP4MLP(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("GB10_TEST_MODEL"), "local BF16 checkpoint required")
    @torch.inference_mode()
    def test_gdn_input_only_and_packed_gate_order(self):
        from gb10infer import Engine
        from gb10infer.model import Weights

        engine = Engine(os.environ["GB10_TEST_MODEL"], max_model_len=64, max_seqs=1,
                        mtp_depth=0, gdn_input_w4a16=True)
        try:
            runner = engine.runner
            gdn = [layer for layer in runner.layers if layer.kind == "linear_attention"]
            self.assertEqual(len(gdn), 24)
            self.assertTrue(all(isinstance(layer.proj, NVFP4A16Weight) for layer in gdn))
            self.assertTrue(all(isinstance(layer.proj, torch.Tensor) for layer in runner.layers
                                if layer.kind == "full_attention"))
            self.assertTrue(all(isinstance(w, torch.Tensor) for layer in runner.layers
                                for w in (layer.out, layer.gate_up, layer.down)))
            # The GDN kernels index flattened [qkv, z, b, a] with a 12,352-element row stride.
            prefix = "model.language_model.layers.0.linear_attn.in_proj_"
            with ExitStack() as stack:
                checkpoint = Weights(engine.path, engine.device, stack)
                original = checkpoint.packed([prefix + name + ".weight" for name in ("qkv", "z", "b", "a")])
            edges = [0, 8191, 8192, 12287, 12288, 12319, 12320, 12351]
            reference = rounded_fp4(original[edges], global_scale(original))
            rng = torch.Generator(device=engine.device).manual_seed(512)
            x = torch.randn(5, 4096, dtype=torch.bfloat16, device=engine.device, generator=rng)
            y = gdn[0].proj.linear(x)
            self.assertEqual(y.shape, (5, 12352))
            self.assertEqual(y.stride(), (12352, 1))
            ref = F.linear(x.float(), reference)
            self.assertLess(((y[:, edges].float() - ref).norm() / ref.norm()).item(), .015)
        finally:
            engine.close()

    @torch.inference_mode()
    def test_draft_prefix_keeps_bf16_verifier_and_sparse_tail(self):
        from gb10infer.model import ModelRunner
        runner = ModelRunner.__new__(ModelRunner)
        runner.head = torch.zeros(320, 4096, dtype=torch.bfloat16, device="cuda")
        runner.head[7, 0] = 3
        runner.head[129, 1] = 4
        runner.head[270, 1] = 6
        runner.draft_head_size = 131
        runner.draft_head = NVFP4A16Weight(runner.head[:131])
        hidden = torch.eye(2, 4096, dtype=runner.head.dtype, device="cuda")
        # Row 1 has its full-vocabulary winner outside the packed prefix.
        tail = torch.tensor([[260, 270], [260, 270]], dtype=torch.int32, device="cuda")
        self.assertEqual(runner.propose(hidden, tail, 131).tolist(), [7, 270])
        without_winner = torch.full_like(tail, 260)
        self.assertEqual(runner.propose(hidden, without_winner, 131).tolist(), [7, 129])
        # A changed prefix uses its matching dense slice, even after packing a larger one.
        self.assertEqual(runner.propose(hidden, without_winner, 128).tolist(), [7, 0])
        self.assertEqual(runner.propose(hidden, None, 0).tolist(), [7, 270])
        self.assertTrue(torch.equal(runner.logits(hidden), F.linear(hidden, runner.head)))

    @torch.inference_mode()
    def test_dense_projections_and_zero_groups(self):
        rng = torch.Generator(device="cuda").manual_seed(8)
        weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16, generator=rng)
        weight[:, :16] = 0
        x = torch.randn(8, 512, device="cuda", dtype=torch.bfloat16, generator=rng)
        x[0] = 0
        reference_weight = rounded_fp4(weight)
        calibration_scale = global_scale(x) * 1.6
        for op, reference_x in ((NVFP4A16Weight(weight), x.float()), (NVFP4A4Weight(weight), rounded_fp4(x)),
                                (NVFP4A4Weight(weight, calibration_scale.item()), rounded_fp4(x, calibration_scale))):
            ref = F.linear(reference_x, reference_weight)
            y = op.linear(x).float()
            self.assertTrue(torch.equal(y[0], torch.zeros_like(y[0])))
            self.assertLess(((y - ref).norm() / ref.norm()).item(), .015)
            self.assertEqual(torch.count_nonzero(op.linear(torch.zeros_like(x))).item(), 0)
