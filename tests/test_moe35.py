"""Numerical check against independently unpacked experts in the official 35B checkpoint."""

from contextlib import ExitStack
from importlib.util import find_spec
import os
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

from gb10infer.model import Weights


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)
                     and find_spec("vllm") is not None, "GB10 with vLLM expert operators required")
class ExpertAlignment(unittest.TestCase):
    def test_stable_indices_padding_and_large_batches(self):
        from gb10infer.moe import align_experts
        gen = torch.Generator().manual_seed(83)
        for rows, block in ((1, 8), (28, 8), (256, 16), (517, 48), (1057, 64)):
            scores = torch.randn(rows, 256, generator=gen)
            scores[:, :6] += 5  # Hot experts span multiple blocks, interleaved with rare experts.
            selected = scores.topk(8, dim=1).indices.int()
            flat = selected.flatten()
            expected_ids, expected_owners = [], []
            for eid in range(256):
                ids = torch.where(flat == eid)[0].tolist()
                pad = -len(ids) % block
                expected_ids.extend(ids + [flat.numel()] * pad)
                expected_owners.extend([eid] * ((len(ids) + pad) // block))
            for _ in range(2):
                tokens, owners, count = align_experts(selected.cuda(), block)
                self.assertEqual(count.item(), len(expected_ids))
                self.assertEqual(tokens[:len(expected_ids)].tolist(), expected_ids)
                self.assertEqual(owners[:len(expected_owners)].tolist(), expected_owners)


def unpack(reader, prefix):
    codes = reader.get(prefix + ".qweight")
    shifts = torch.arange(0, 32, 4, device=codes.device)
    # GPTQ packs eight input channels per word of qweight, and eight output channels per word of qzeros.
    values = ((codes[:, None, :] >> shifts[None, :, None]) & 15).reshape(-1, codes.shape[1])
    zeros = ((reader.get(prefix + ".qzeros")[:, :, None] >> shifts) & 15).reshape(-1, codes.shape[1])
    groups = reader.get(prefix + ".g_idx").long()
    scales = reader.get(prefix + ".scales").float()
    return ((values.float() - zeros[groups]) * scales[groups]).T.contiguous()


@unittest.skipUnless(os.environ.get("GB10_TEST_MOE_MODEL"), "set GB10_TEST_MOE_MODEL to the official GPTQ-Int4 snapshot")
class MoECheckpoint(unittest.TestCase):
    @torch.inference_mode()
    def test_routed_and_shared_experts(self):
        from gb10infer.moe import SparseMoE

        with ExitStack() as stack:
            reader = Weights(Path(os.environ["GB10_TEST_MOE_MODEL"]), torch.device("cuda:0"), stack)
            prefix = "model.language_model.layers.0.mlp."
            layer = SparseMoE(reader, prefix, draft=False)
            rng = torch.Generator(device="cuda").manual_seed(35512)
            x = torch.randn(5, 2048, dtype=torch.bfloat16, device="cuda", generator=rng)
            prob, ids = F.linear(x, reader.get(prefix + "gate.weight")).float().softmax(-1).topk(8)
            prob = (prob / prob.sum(-1, keepdim=True)).bfloat16()
            gold = torch.zeros_like(x, dtype=torch.float32)
            for eid in ids.unique().tolist():
                rows, ranks = torch.where(ids == eid)
                path = f"{prefix}experts.{eid}."
                hidden = x[rows].float()
                gate = F.linear(hidden, unpack(reader, path + "gate_proj"))
                up = F.linear(hidden, unpack(reader, path + "up_proj"))
                output = F.linear(F.silu(gate) * up, unpack(reader, path + "down_proj"))
                gold.index_add_(0, rows, prob[rows, ranks, None].float() * output)
            shared = prefix + "shared_expert."
            gate = F.silu(F.linear(x.float(), reader.get(shared + "gate_proj.weight").float()))
            up = F.linear(x.float(), reader.get(shared + "up_proj.weight").float())
            output = F.linear(gate * up, reader.get(shared + "down_proj.weight").float())
            gold += F.linear(x.float(), reader.get(prefix + "shared_expert_gate.weight").float()).sigmoid() * output
            actual = layer(x).float()
            self.assertLess(((actual - gold).norm() / gold.norm()).item(), .025)
            self.assertGreater(F.cosine_similarity(actual, gold).min().item(), .999)
