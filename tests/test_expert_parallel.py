"""Replay a leader's cache commands on the follower and verify TP=2 / RDMA helpers."""

from contextlib import ExitStack
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.distributed as dist

from gb10infer.cache import Batch
from gb10infer.expert_parallel import (
    CMD_DRAFT_INIT, CMD_DRAFT_STEP, CMD_STOP, CMD_TARGET,
    ExpertParallel, _decode_command, _encode_draft_init, _encode_draft_step, _encode_target, _load_rdma_module,
)


class BinaryControlCodecTests(unittest.TestCase):
    def test_roundtrip_all_commands(self):
        events = [("acquire", 0, 128), ("commit", [0, 1], [3, 2]), ("release", 1)]
        rows = [(0, 10, 5, True), (1, 0, 32, False)]
        raw_t = _encode_target(events, rows, [1, 2, 3], [0, 2], True, False)
        self.assertEqual(
            _decode_command(raw_t),
            (CMD_TARGET, events, rows, [1, 2, 3], [0, 2], True, False),
        )

        raw_di0 = _encode_draft_init(rows, [4, 5], [0, 1], [1], [2], True, True)
        self.assertEqual(
            _decode_command(raw_di0),
            (CMD_DRAFT_INIT, rows, [4, 5], [0, 1], [1], [2], True, True, 0, [], []),
        )

        raw_di4 = _encode_draft_init(rows, [4, 5], [0, 1], [1], [2], True, True,
                                     unroll_depth=4, ready_slots=[0], ready_pos=[15])
        self.assertEqual(
            _decode_command(raw_di4),
            (CMD_DRAFT_INIT, rows, [4, 5], [0, 1], [1], [2], True, True, 4, [0], [15]),
        )

        raw_ds = _encode_draft_step([(0, 15, 1, False)], [99], [0], True)
        self.assertEqual(_decode_command(raw_ds), (CMD_DRAFT_STEP, [(0, 15, 1, False)], [99], [0], True))

        raw_ds_none = _encode_draft_step([(0, 16, 1, False)], [100], None, False)
        self.assertEqual(_decode_command(raw_ds_none), (CMD_DRAFT_STEP, [(0, 16, 1, False)], [100], None, False))

        self.assertEqual(_decode_command(bytes([CMD_STOP])), (CMD_STOP,))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA cache required")
class ExpertParallelCommands(unittest.TestCase):
    def test_partial_accept_release_and_reuse_with_graph_budget(self):
        store = dist.TCPStore("127.0.0.1", 0, 1, True)
        device = torch.device("cuda:0")
        leader = ExpertParallel(store, 0, device, mode="legacy")
        follower = ExpertParallel(store, 1, device, mode="legacy")

        def cache_for(rank):
            return rank.cache_type(1, 64, 4, 4, device, defer_gdn=True, long_verify=True,
                                   attention_layers=1, gdn_layers=1)

        first, second = cache_for(leader), cache_for(follower)
        expected, observed = [], []

        def send(slot, pos, ids, trial, allow_capture):
            rows = [(slot, pos, len(ids), trial)]
            leader.submit(first, rows, ids, allow_capture)
            expected.append((ids, Batch(first, rows).data.tolist(), allow_capture))

        slot = first.acquire(32)
        send(slot, 0, [91], False, True)
        send(slot, 1, [10, 11, 12, 13, 14], True, True)
        first.commit([slot], [3])
        send(slot, 4, [13, 52, 53, 54, 55], True, False)
        first.release(slot)
        self.assertEqual(first.acquire(48), slot)
        send(slot, 0, [99], False, False)
        store.queue_push("target", "null")

        def record(ids, batch):
            self.assertEqual(ids.tolist(), batch.host_ids)
            observed.append((batch.host_ids, batch.data.tolist(), batch.allow_capture))

        engine = SimpleNamespace(cache=second, runner=SimpleNamespace(forward=record),
                                 _ids=lambda ids: second.upload(ids, torch.long))
        follower.follow(engine)
        self.assertEqual(observed, expected)
        self.assertEqual(second.reserved, first.reserved)
        self.assertEqual(second.pages, first.pages)
        self.assertEqual(first.events, [])

    def test_tp2_binary_target_and_unrolled_draft_replay(self):
        store = dist.TCPStore("127.0.0.1", 0, 1, True)
        device = torch.device("cuda:0")
        leader = ExpertParallel(store, 0, device, mode="tp2")
        follower = ExpertParallel(store, 1, device, mode="tp2")

        def cache_for(rank):
            return rank.cache_type(2, 64, 4, 8, device, defer_gdn=True, long_verify=True,
                                   q_heads=8, kv_heads=1, gdn_v_heads=16, attention_layers=1, gdn_layers=1)

        first, second = cache_for(leader), cache_for(follower)
        slot = first.acquire(32)
        rows = [(slot, 0, 4, False)]
        leader.submit_target(first, rows, [10, 11, 12, 13], [3], False, True)
        Batch(first, rows)
        leader.submit_draft_init([(slot, 0, 4, False)], [11, 12, 13, 14], [0, 1, 2, 3], [3], [0],
                                 True, True, unroll_depth=4, ready_slots=[slot], ready_pos=[4])
        for s in range(3):
            Batch(first, [(slot, 4 + s, 1, False)], draft=True)
        leader.send_stop()

        events = []

        def fake_forward(ids, batch, previous=None):
            events.append(("fwd", previous is not None, ids.tolist(), batch.allow_capture))
            return torch.zeros((len(ids), 16), device=device, dtype=torch.bfloat16)

        def fake_greedy(hidden, need_full, allow_capture=True):
            events.append(("greedy", len(hidden), need_full, allow_capture))
            return torch.zeros((len(hidden), 512), device=device, dtype=torch.bfloat16), None

        def fake_unrolled(last, cands, prefix, step_batches, depth, allow_capture=True):
            events.append(("unroll", len(last), depth, [b.rows for b in step_batches], allow_capture))
            return torch.zeros((len(last), depth), device=device, dtype=torch.long)

        runner = SimpleNamespace(
            forward=fake_forward,
            greedy_and_logits=fake_greedy,
            propose_unrolled_parallel=fake_unrolled,
        )
        engine = SimpleNamespace(cache=second, runner=runner, draft_vocab_prefix=32768,
                                 _ids=lambda ids: second.upload(ids, torch.long))
        follower.follow(engine)
        self.assertEqual(events[0], ("fwd", False, [10, 11, 12, 13], True))
        self.assertEqual(events[1], ("greedy", 1, False, True))
        self.assertEqual(events[2], ("fwd", True, [11, 12, 13, 14], True))
        self.assertEqual(events[3][0], "unroll")
        self.assertEqual(events[3][2], 4)
        self.assertEqual(events[3][3], [[(slot, 4, 1, False)], [(slot, 5, 1, False)], [(slot, 6, 1, False)]])
        self.assertEqual(second.pages, first.pages)


class RdmaHelpersTests(unittest.TestCase):
    @staticmethod
    def _find_rdma():
        so_env = os.environ.get("GB10_RDMA_SO")
        cands = [Path(so_env)] if so_env else [
            Path("/rdma/gb10_rdma.so"),
            Path.home() / ".cache/gb10infer/rdma/gb10_rdma.so",
        ]
        p = next((c for c in cands if c.is_file()), None)
        return _load_rdma_module(p) if p is not None else None

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_router_topk8_matches_pytorch(self):
        mod = self._find_rdma()
        if mod is None:
            self.skipTest("gb10_rdma.so not built")
        torch.manual_seed(42)
        logits = torch.randn((40, 256), device="cuda", dtype=torch.bfloat16)
        probs, ids = mod.fused_router_topk8(logits)
        full_scores = logits.float().softmax(dim=-1)
        scores, ref_ids = full_scores.sort(dim=-1, descending=True, stable=True)
        scores, ref_ids = scores[:, :8], ref_ids[:, :8]
        ref_probs = (scores / scores.sum(dim=-1, keepdim=True)).to(torch.bfloat16).float()
        self.assertTrue(torch.equal(ids, ref_ids.int()))
        torch.testing.assert_close(probs, ref_probs, atol=0.0, rtol=0.0)

    def test_ple_gather_u8_matches_numpy(self):
        mod = self._find_rdma()
        if mod is None:
            self.skipTest("gb10_rdma.so not built")
        rng = np.random.default_rng(7)
        shards = [rng.integers(0, 256, size=(64, 128), dtype=np.uint8) for _ in range(128)]
        ptrs = torch.tensor([s.ctypes.data for s in shards], dtype=torch.int64)
        indices = rng.integers(0, 128 * 64, size=(40 * 16,), dtype=np.int64)
        out = torch.empty((40, 2048), dtype=torch.uint8)
        mod.ple_gather_u8(ptrs, 64, torch.from_numpy(indices), out)
        owners, local = np.divmod(indices, 64)
        ref = np.stack([shards[o][l] for o, l in zip(owners, local)]).reshape(40, 2048)
        self.assertTrue(np.array_equal(out.numpy(), ref))
        if torch.cuda.is_available() and hasattr(mod, "ple_dequant_fp8_bf16"):
            u8_gpu = out.cuda()
            for scale_dtype in (torch.float32, torch.bfloat16):
                scale = torch.tensor(0.03125, device="cuda", dtype=scale_dtype)
                got = torch.empty((40, 2048), device="cuda", dtype=torch.bfloat16)
                mod.ple_dequant_fp8_bf16(u8_gpu, scale, got)
                ref_bf16 = (u8_gpu.view(torch.float8_e4m3fn).bfloat16() * scale).to(torch.bfloat16)
                torch.testing.assert_close(got, ref_bf16, atol=0.0, rtol=0.0, equal_nan=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_router_topk8_sgate_and_fast_align(self):
        from gb10infer.moe import align_experts

        mod = self._find_rdma()
        if mod is None:
            self.skipTest("gb10_rdma.so not built")
        torch.manual_seed(11)
        logits = torch.randn((8, 264), device="cuda", dtype=torch.bfloat16)
        probs, ids, sgate = mod.fused_router_topk8_sgate(logits)
        ref_probs, ref_ids = mod.fused_router_topk8(logits[:, :256].contiguous())
        self.assertTrue(torch.equal(ids, ref_ids))
        torch.testing.assert_close(probs, ref_probs, atol=0.0, rtol=0.0)
        torch.testing.assert_close(sgate, logits[:, 256:257], atol=0.0, rtol=0.0)

        for rows in (1, 5, 8):
            eids = torch.stack([torch.randperm(256, device="cuda")[:8] for _ in range(rows)]).int().contiguous()
            t_ref, o_ref, c_ref = align_experts(eids, 8, None)
            t_new, o_new, c_new = mod.fast_align_experts(eids, 8)
            n_pad = c_ref.item()
            self.assertEqual(c_new.item(), n_pad)
            self.assertTrue(torch.equal(t_new[:n_pad], t_ref[:n_pad]))
            self.assertTrue(torch.equal(o_new[:n_pad // 8], o_ref[:n_pad // 8]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_qsa_paged_attn_matches_indexed_context(self):
        from gb10infer.qwen4_ops import _indexed_context, _qsa_paged_attn

        torch.manual_seed(3)
        k = torch.randn((150, 16, 1, 256), device="cuda", dtype=torch.bfloat16)
        v = torch.randn((150, 16, 1, 256), device="cuda", dtype=torch.bfloat16)
        # Test both split-S decode path (rows=5) and direct prefill path (rows=32)
        for rows in (5, 32):
            q = torch.randn((rows, 8, 256), device="cuda", dtype=torch.bfloat16)
            addr = torch.randint(0, 150 * 16, (rows, 2051), device="cuda", dtype=torch.long)
            valid = torch.ones((rows, 2051), device="cuda", dtype=torch.bool)
            valid[:, -2:] = False
            ref = _indexed_context(q, k, v, addr, valid)
            got = _qsa_paged_attn(q, k, v, addr, valid)
            torch.testing.assert_close(got, ref, rtol=0.02, atol=0.005)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fla_gdn_varlen_matches_delta(self):
        from gb10infer.cache import Batch, HybridCache
        import gb10infer.ops as ops

        if ops._fla_chunk_gdn is None:
            self.skipTest("vllm FLA chunk_gated_delta_rule unavailable")
        dev = torch.device("cuda")
        torch.manual_seed(5)
        v_heads = 16
        conv_w = v_heads * 256
        stride = conv_w + v_heads * 128 + 2 * v_heads
        proj = torch.randn((192, stride), device=dev, dtype=torch.bfloat16) * 0.25
        conv_wt = torch.randn((conv_w, 4), device=dev, dtype=torch.bfloat16) * 0.2
        decay = -torch.rand((v_heads,), device=dev, dtype=torch.float32) * 0.2
        dt_bias = torch.randn((v_heads,), device=dev, dtype=torch.bfloat16) * 0.1
        gate_norm = torch.randn((128,), device=dev, dtype=torch.bfloat16) * 0.1
        c_ref = HybridCache(4, 256, 4, 32, dev, q_heads=8, kv_heads=1, gdn_v_heads=v_heads, attention_layers=1, gdn_layers=1)
        c_fla = HybridCache(4, 256, 4, 32, dev, q_heads=8, kv_heads=1, gdn_v_heads=v_heads, attention_layers=1, gdn_layers=1)
        s0, s1 = c_ref.acquire(128), c_ref.acquire(128)
        f0, f1 = c_fla.acquire(128), c_fla.acquire(128)
        init = torch.randn((2, v_heads, 128, 128), device=dev, dtype=torch.float32) * 0.1
        c_ref.state[0, s0].copy_(init[0]); c_ref.state[0, s1].copy_(init[1])
        c_fla.state[0, f0].copy_(init[0]); c_fla.state[0, f1].copy_(init[1])
        b_ref = Batch(c_ref, [(s0, 0, 128, False), (s1, 0, 64, False)])
        b_fla = Batch(c_fla, [(f0, 0, 128, False), (f1, 0, 64, False)])
        prev_env = os.environ.get("GB10_FLA_GDN")
        try:
            os.environ["GB10_FLA_GDN"] = "0"
            out_ref = ops.gdn(proj, conv_wt, decay, dt_bias, gate_norm, c_ref, 0, b_ref, sigmoid_gate=True)
            os.environ["GB10_FLA_GDN"] = "1"
            out_fla = ops.gdn(proj, conv_wt, decay, dt_bias, gate_norm, c_fla, 0, b_fla, sigmoid_gate=True)
        finally:
            if prev_env is None:
                os.environ.pop("GB10_FLA_GDN", None)
            else:
                os.environ["GB10_FLA_GDN"] = prev_env
        torch.testing.assert_close(out_fla, out_ref, rtol=0.02, atol=0.02)
        torch.testing.assert_close(c_fla.state[0, f0], c_ref.state[0, s0], rtol=0.01, atol=0.005)
        torch.testing.assert_close(c_fla.state[0, f1], c_ref.state[0, s1], rtol=0.01, atol=0.005)


@unittest.skipUnless(torch.cuda.is_available() and os.environ.get("GB10_TEST_QWEN4"), "Qwen4 checkpoint required")
class TP2EquivalenceTests(unittest.TestCase):
    def test_tp_int4_experts_matches_single_gpu(self):
        from gb10infer.model import Weights
        from gb10infer.moe import CompressedInt4Experts, TPInt4Experts

        path = Path(os.environ["GB10_TEST_QWEN4"])
        device = torch.device("cuda:0")
        with ExitStack() as stack:
            reader = Weights(path, device, stack)
            ref = CompressedInt4Experts(reader, "model.language_model.layers.0.mlp.")
            tp0 = TPInt4Experts(reader, "model.language_model.layers.0.mlp.", tp_rank=0)
            tp1 = TPInt4Experts(reader, "model.language_model.layers.0.mlp.", tp_rank=1)
        torch.manual_seed(0)
        x = torch.randn((8, 2048), device=device, dtype=torch.bfloat16) * 0.2
        logits = torch.randn((8, 256), device=device, dtype=torch.bfloat16)
        scores, ids = logits.float().softmax(dim=-1).topk(8, dim=-1)
        probs = (scores / scores.sum(dim=-1, keepdim=True)).to(torch.bfloat16).float()
        ids = ids.int()
        y_ref = ref(x, probs, ids)
        y_tp = (tp0(x, probs, ids) + tp1(x, probs, ids)).to(torch.bfloat16)
        max_diff = (y_ref.float() - y_tp.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_tp.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.9999)
        self.assertLess(max_diff, 0.05)
