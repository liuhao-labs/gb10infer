from contextlib import ExitStack
import os
from pathlib import Path
import unittest
from importlib.util import find_spec

import torch
import torch.nn.functional as F

from gb10infer.nvfp4 import activation_factors, global_scale
from test_nvfp4 import rounded_fp4, unpack_fp4


@unittest.skipUnless(find_spec("vllm") and torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1),
                     "GB10 NVFP4 kernels required")
class RoutedNVFP4(unittest.TestCase):
    @torch.inference_mode()
    def test_expert_shard_routes_exclude_remote_rows_and_padding(self):
        from gb10infer.nvfp4_routing import verification_routes

        mixed = [0, 1, 126, 127, 128, 129, 254, 255]
        for rows in (1, 5, 40, 64):
            ids = torch.tensor([mixed, list(range(8))] * rows, dtype=torch.int32, device="cuda")[:rows]
            for first in (0, 128):
                offsets, scale_offsets, _, _, keys, inverse, active = verification_routes(
                    ids, 128, 2048, 512, compact=True, first_expert=first)
                flat = ids.flatten()
                owned = (flat >= first) & (flat < first + 128)
                counts = torch.bincount((flat[owned] - first).long(), minlength=128)
                with self.subTest(rows=rows, first=first):
                    self.assertTrue(torch.equal(offsets.diff(), counts))
                    self.assertTrue(torch.equal(scale_offsets.diff(), (counts + 127) // 128 * 128))
                    self.assertTrue(torch.equal(active[active >= 0], counts.nonzero().flatten()))
                    self.assertTrue(torch.equal(inverse < offsets[-1], owned))
                    stride = 1 << (flat.numel() - 1).bit_length()
                    self.assertTrue(torch.equal(keys[inverse.long()] % stride,
                                                torch.arange(flat.numel(), device="cuda")))

    @torch.inference_mode()
    def test_draft_activation_factors_match_eager_on_zero_and_strided_inputs(self):
        weight = torch.linspace(.001, .12, 256, device="cuda")
        hidden = torch.randn((40, 1024), dtype=torch.bfloat16, device="cuda")
        for x in (hidden[:1], hidden[:32], hidden, hidden[:, ::2], torch.zeros_like(hidden[:8])):
            scale = global_scale(x)
            inverse, alpha = activation_factors(x, weight)
            self.assertTrue(torch.equal(inverse, scale.reciprocal().expand_as(weight)))
            self.assertTrue(torch.equal(alpha, scale * weight))

    @torch.inference_mode()
    def test_short_verifier_replays_changed_routes_and_matches_grouped_gemm(self):
        from gb10infer.nvfp4_moe import ExpertProjection, NVFP4Experts
        from gb10infer.nvfp4_routing import load_verify_mm

        gen = torch.Generator(device="cuda").manual_seed(5206)
        experts, hidden, intermediate = 12, 512, 256
        bank = NVFP4Experts.__new__(NVFP4Experts)
        for name, shape in (("gate_up", (experts, 2 * intermediate, hidden)),
                            ("down", (experts, hidden, intermediate))):
            weights = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen) * .04
            bank_part = ExpertProjection.from_bf16(weights, "cuda")
            scales = torch.linspace(.004, .025, experts, device="cuda")
            bank_part.input_inverse, bank_part.alpha = scales.reciprocal(), scales * bank_part.scale
            setattr(bank, name, bank_part)
        native = load_verify_mm()
        for backend in ([None, native] if native is not None else [None]):
            bank.verify_mm = backend
            for rows, top_k in ((5, 3), (40, 8), (64, 8)):
                # Leave a stride between input columns and between routing IDs.
                x = torch.randn((rows, hidden * 2), device="cuda", dtype=torch.bfloat16, generator=gen)[:, ::2]
                ids = torch.zeros((rows, 2 * top_k), dtype=torch.int, device="cuda")[:, ::2]
                probabilities = torch.randn((rows, top_k), device="cuda", generator=gen).softmax(-1)
                bank(x, probabilities, ids)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = bank(x, probabilities, ids)
                for spread in (False, True):
                    if spread:
                        ids.copy_(torch.randn((rows, experts), device="cuda", generator=gen).topk(top_k).indices)
                    else:
                        ids.copy_(torch.arange(top_k, device="cuda").expand(rows, -1))
                    ref = bank._grouped(x.contiguous(), ids.contiguous()).view(rows, top_k, hidden)
                    expected = (ref * probabilities.bfloat16().unsqueeze(-1)).sum(1)
                    graph.replay()
                    with self.subTest(native=backend is not None, rows=rows, spread=spread):
                        self.assertTrue(torch.equal(captured, expected))

    @torch.inference_mode()
    def test_both_fp4_gemms_with_calibrated_and_live_scales(self):
        from gb10infer.nvfp4_moe import ExpertProjection, NVFP4Experts

        gen = torch.Generator(device="cuda").manual_seed(345)
        def rand(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=gen)

        experts, k, n = 12, 512, 256
        bank = NVFP4Experts.__new__(NVFP4Experts)
        w1, w2 = rand(experts, 2 * n, k) * .05, rand(experts, k, n) * .04
        bank.gate_up = ExpertProjection.from_bf16(w1, "cuda")
        bank.down = ExpertProjection.from_bf16(w2, "cuda")
        w1, w2 = [torch.stack([rounded_fp4(w) for w in weights]) for weights in (w1, w2)]
        a1 = torch.linspace(.003, .03, experts, device="cuda")
        a2 = torch.linspace(.002, .05, experts, device="cuda")
        for calibrated in (False, True):
            if calibrated:
                for projection, scale in ((bank.gate_up, a1), (bank.down, a2)):
                    projection.input_inverse, projection.alpha = scale.reciprocal(), scale * projection.scale
            for rows in (1, 5, 40, 256):
                x = rand(rows, k)
                scores, ids = rand(rows, experts - 2).float().topk(8)
                probs, ids = scores.softmax(-1), ids.int()
                got = bank(x, probs, ids)
                mids = x.new_empty((rows, 8, n))
                expected = x.new_empty((rows, 8, k))
                assignments = [(e, *torch.where(ids == e)) for e in ids.unique().tolist()]
                for e, tokens, ranks in assignments:
                    a = rounded_fp4(x[tokens], a1[e:e + 1] if calibrated else global_scale(x))
                    gu = F.linear(a, w1[e]).bfloat16().float()
                    gate, up = gu.chunk(2, dim=-1)
                    mids[tokens, ranks] = (F.silu(gate) * up).bfloat16()
                dynamic_scale = global_scale(mids)
                for e, tokens, ranks in assignments:
                    a = rounded_fp4(mids[tokens, ranks], a2[e:e + 1] if calibrated else dynamic_scale)
                    expected[tokens, ranks] = F.linear(a, w2[e]).bfloat16()
                ref = (expected * probs.bfloat16().unsqueeze(-1)).sum(1)
                error = (got.float() - ref.float()).norm() / ref.float().norm()
                with self.subTest(rows=rows, calibrated=calibrated):
                    self.assertLess(error.item(), .025)
                    self.assertTrue(torch.isfinite(got).all())
                if rows in (1, 256):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = bank(x, probs, ids)
                    x.zero_()
                    graph.replay()
                    self.assertEqual(captured.count_nonzero().item(), 0)

    @unittest.skipUnless(os.environ.get("GB10_TEST_QWEN4_NVFP4"), "ModelOpt Qwen4 snapshot required")
    @torch.inference_mode()
    def test_modelopt_expert_weights_and_calibrated_input_scales(self):
        from gb10infer.model import Weights
        from gb10infer.nvfp4_moe import NVFP4Experts

        prefix = "model.language_model.layers.0.mlp."
        with ExitStack() as stack:
            reader = Weights(Path(os.environ["GB10_TEST_QWEN4_NVFP4"]), torch.device("cuda:0"), stack)
            bank = NVFP4Experts(reader, prefix)
            gen = torch.Generator(device="cuda").manual_seed(765)
            for rows in (1, 5):
                x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, generator=gen)
                scores, ids = torch.randn(rows, 256, device="cuda", generator=gen).topk(8)
                probs = scores.softmax(-1).bfloat16()
                ref = x.new_empty((rows, 8, 2048))
                for e in ids.unique().tolist():
                    token, rank = torch.where(ids == e)
                    path = f"{prefix}experts.{e}."
                    def projection(name, values):
                        key = path + name + "."
                        act = rounded_fp4(values, reader.get(key + "input_scale").reshape(1))
                        weight = unpack_fp4(reader.get(key + "weight"), reader.get(key + "weight_scale"),
                                            reader.get(key + "weight_scale_2"))
                        return F.linear(act, weight).bfloat16()
                    gate = projection("gate_proj", x[token]).float()
                    up = projection("up_proj", x[token]).float()
                    ref[token, rank] = projection("down_proj", (F.silu(gate) * up).bfloat16())
                got = bank(x, probs.float(), ids.int()).float()
                expected = (ref * probs.unsqueeze(-1)).sum(1).float()
                self.assertLess(float((got - expected).norm() / expected.norm()), .025)
