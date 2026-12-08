import unittest

import torch
import torch.nn.functional as F

from gb10infer import ops
from gb10infer.cache import Batch, HybridCache
from gb10infer.model import FP8Weight, project


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1), "GB10 required")
class HybridKernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(956)
        self.device = torch.device("cuda:0")
        self.cache = HybridCache(2, 128, 2, 16, self.device)
        self.slots = [self.cache.acquire(128) for _ in range(2)]

    def rand(self, *shape, scale=1.):
        return (torch.randn(shape, device=self.device) * scale).bfloat16()

    def test_moe_residual_norm_uses_unrounded_sum(self):
        w = self.rand(2048, scale=.15)
        for n in (1, 5, 40, 256):
            x, r = [self.rand(n, 2064)[:, :2048] for _ in range(2)]
            r[0] = -x[0]
            y, residual = ops.residual_norm_2048(x, r, w)
            summed = x.float() + r.float()
            gold = (summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)) * (1 + w.float())
            self.assertTrue(torch.equal(residual, summed.bfloat16()))
            torch.testing.assert_close(y.float(), gold.bfloat16().float(), rtol=.008, atol=0)

    def test_shared_expert_sum_preserves_bf16_rounding(self):
        from gb10infer.moe import merge_shared
        for n in (1, 5, 40, 256):
            routed, shared, gate = self.rand(n, 2048), self.rand(n, 2048), self.rand(n, 1)
            routed[0, 0], shared[0, 0], gate[0, 0] = -.31640625, -1.7734375, .376953125
            self.assertTrue(torch.equal(merge_shared(routed, shared, gate), routed + shared * gate.sigmoid()))

    def test_fp8_row_scales_padding_and_projection(self):
        weight = self.rand(128, 12288, scale=.015)
        packed = FP8Weight(weight)
        for width in (4096, 12288):
            x = self.rand(3, width + 16)[:, :width]
            x[0].zero_()
            x[1].mul_(1e-7)
            q, scale = ops.row_fp8(x)
            expected = x.float().abs().amax(1, keepdim=True) / 448.
            expected[0] = 1.
            torch.testing.assert_close(scale, expected, atol=0., rtol=1e-6)
            # A subnormal E4M3 value has a fixed half-ULP of scale / 1024.
            self.assertTrue(((q.float() * scale - x.float()).abs() <= .065 * x.float().abs() + scale / 1024).all())
        output = project(x, packed)
        self.assertTrue(torch.isfinite(output).all() and (output[0] == 0).all())
        exact = (q.float() @ packed.data.float().T) * scale * packed.scale.T
        torch.testing.assert_close(output.float(), exact, atol=2e-5, rtol=.005)

    def test_swiglu_fp8_matches_separate_rounding(self):
        for rows in (16, 24, 256):
            gate_up = self.rand(rows, 24576)
            gate_up[0].zero_()
            gate_up[1].mul_(.0001)
            expected, expected_scale = ops.row_fp8(ops.swiglu(gate_up))
            fused, scale = ops.swiglu_fp8(gate_up)
            self.assertTrue(torch.equal(fused.view(torch.uint8), expected.view(torch.uint8)))
            self.assertTrue(torch.equal(scale, expected_scale))

    def test_gdn_chunk_and_partial_commit(self):
        cache = self.cache
        p = self.rand(14, 12352, scale=.6)
        weight = self.rand(8192, 4, scale=.6)
        a = -torch.rand(32, device=self.device)
        dt = self.rand(32)
        norm = self.rand(128).float()
        # Other layers are idle in this kernel-level fixture.
        cache.delta_trace.zero_()
        cache.conv_trace.zero_()
        def run(x, rows):
            return ops.gdn(x, weight, a, dt, norm, cache, 0, Batch(cache, rows))

        def reference(x):
            h = torch.zeros(32, 128, 128, device=self.device)
            c = torch.zeros(3, 8192, device=self.device, dtype=torch.bfloat16)
            outputs = []
            for row in x:
                window = torch.cat((c, row[None, :8192]))
                y = F.silu((window.float() * weight.T.float()).sum(0)).bfloat16().float()
                c = window[1:]
                q, k, v = y.split((2048, 2048, 4096))
                def normalized(z):
                    z = z.view(16, 128).repeat_interleave(2, 0)
                    return z * (z.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
                q, k = normalized(q) / (128**.5), normalized(k)
                decay = (a * F.softplus(row[12320:].float() + dt.float())).exp()
                h = h * decay[:, None, None]
                delta = (v.view(32, 128) - (h * k[:, None, :]).sum(-1)) * row[12288:12320].float().sigmoid()[:, None]
                h = h + delta[:, :, None] * k[:, None, :]
                core = (h * q[:, None, :]).sum(-1).bfloat16().float()
                gated = core * (core.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * norm
                outputs.append((gated * F.silu(row[8192:12288].float().view(32, 128))).flatten().bfloat16())
            return torch.stack(outputs), c, h

        prefixes = (p[:5], p[5:8])
        proposals = (p[8:11], p[11:14])
        out = run(p[:8], [(0, 0, 5, False), (1, 0, 3, False)])
        for j, z in enumerate(prefixes):
            ref, _, _ = reference(z)
            torch.testing.assert_close(out[:5] if j == 0 else out[5:], ref, atol=.008, rtol=.02)
        initial_s, initial_c = cache.state[0].clone(), cache.conv[0].clone()
        verified = run(p[8:], [(0, 5, 3, True), (1, 3, 3, True)])
        self.assertTrue(torch.equal(initial_s, cache.state[0]) and torch.equal(initial_c, cache.conv[0]))
        cache.commit([0, 1], [1, 3])
        for i, n in enumerate((1, 3)):
            ref, _, _ = reference(torch.cat((prefixes[i], proposals[i])))
            torch.testing.assert_close(verified[i*3:i*3+3], ref[-3:], atol=.008, rtol=.02)
            _, conv, s = reference(torch.cat((prefixes[i], proposals[i][:n])))
            self.assertTrue(torch.equal(cache.conv[0, i], conv))
            torch.testing.assert_close(cache.state[0, i], s, atol=3e-4, rtol=.02)

    def test_paged_causal_suffix_and_gate(self):
        self.check_paged_causal_suffix_and_gate(self.cache)

    def test_two_kv_heads_paged_causal_suffix_and_gate(self):
        cache = HybridCache(2, 128, 4, 16, self.device, kv_heads=2, attention_layers=10, gdn_layers=30)
        for _ in range(2):
            cache.acquire(128)
        self.check_paged_causal_suffix_and_gate(cache)

    def test_moe_chunked_prefill_with_small_split_workspace(self):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper
        cache = HybridCache(1, 400, 0, 25, self.device, kv_heads=2, attention_layers=1, gdn_layers=1)
        slot = cache.acquire(400)
        workspace = torch.empty(1024**2, dtype=torch.uint8, device=self.device)
        cache.attention = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
        p = torch.zeros((379, 9216), device=self.device, dtype=torch.bfloat16)
        p[:, -512:-256] = 2
        p[:, -256:] = 4
        w = p.new_zeros(256)
        cs = p.new_ones((400, 32))
        sn = torch.zeros_like(cs)
        for start, end in ((0, 256), (256, 379)):
            batch = Batch(cache, [(slot, start, end - start, False)])
            out = ops.attention(p[start:end], w, w, cs, sn, cache, 0, batch)
            self.assertTrue(torch.all(out[:, :2048] == 1) and torch.all(out[:, 2048:] == 2))

    def check_paged_causal_suffix_and_gate(self, cache):
        cache.free_pages[:] = [*range(0, 16, 2), *range(1, 16, 2)]
        wq, wk = self.rand(256, scale=.15), self.rand(256, scale=.15)
        cs = torch.cos(torch.randn(128, 32, device=self.device)).bfloat16()
        sn = torch.sin(torch.randn(128, 32, device=self.device)).bfloat16()
        def go(x, rows):
            return ops.attention(x, wq, wk, cs, sn, cache, 0, Batch(cache, rows))
        def ref(x):
            # Keep the independent attention oracle outside the CUDA process's BLAS path.
            x = x.cpu()
            qg = x[:, :8192].view(-1, 16, 512)
            q, gate = qg.split(256, -1)
            k, v = x[:, 8192:].view(-1, 2 * cache.kv_heads, 256).chunk(2, 1)
            def rotate(t, w):
                t = (F.rms_norm(t.float(), (256,), eps=1e-6) * (1 + w.cpu().float())).bfloat16().float()
                l, r = t[:, :, :32], t[:, :, 32:64]
                c, s = cs[:len(t), None].cpu().float(), sn[:len(t), None].cpu().float()
                return torch.cat((l*c - r*s, r*c + l*s, t[:, :, 64:]), -1).bfloat16().float()
            q, k = rotate(q, wq), rotate(k, wk).repeat_interleave(16 // cache.kv_heads, dim=1)
            v = v.float().repeat_interleave(16 // cache.kv_heads, dim=1)
            attn = torch.einsum("thd,shd->hts", q, k) / 16
            mask = torch.ones(len(x), len(x), dtype=torch.bool, device=x.device).triu(1)
            probs = attn.masked_fill(mask, -torch.inf).softmax(-1)
            ctx = torch.einsum("hts,shd->thd", probs, v).bfloat16().float()
            return (ctx * gate.float().sigmoid()).bfloat16().flatten(1).to(self.device)
        xs = (self.rand(79, 8192 + 512 * cache.kv_heads), self.rand(86, 8192 + 512 * cache.kv_heads))
        go(torch.cat((xs[0][:68], xs[1][:72])), [(0, 0, 68, False), (1, 0, 72, False)])
        short = go(torch.cat((xs[0][68:71], xs[1][72:73])), [(0, 68, 3, False), (1, 72, 1, False)])
        longer = go(torch.cat((xs[0][71:], xs[1][73:])), [(0, 71, 8, False), (1, 73, 13, False)])
        refs = [ref(x) for x in xs]
        cache.single_verify = 9
        block = Batch(cache, [(0, 70, 9, True)])
        self.assertTrue(block.splits)
        trial = ops.attention(xs[0][70:], wq, wk, cs, sn, cache, 0, block)
        torch.testing.assert_close(trial, refs[0][70:], atol=.012, rtol=.025)
        torch.testing.assert_close(short, torch.cat((refs[0][68:71], refs[1][72:73])), atol=.012, rtol=.025)
        torch.testing.assert_close(longer, torch.cat((refs[0][71:], refs[1][73:])), atol=.012, rtol=.025)

    def test_deferred_gdn_ragged_prefixes_and_slot_reuse(self):
        immediate = self.cache
        deferred = HybridCache(2, 128, 2, 16, self.device, defer_gdn=True)
        for _ in self.slots:
            deferred.acquire(128)
        weight = self.rand(8192, 4, scale=.3)
        a, dt, norm = -torch.rand(32, device=self.device), self.rand(32), self.rand(128).float()

        def run(rows):
            x = self.rand(sum(n for _, _, n, _ in rows), 12352, scale=.6)
            answers = [ops.gdn(x, weight, a, dt, norm, c, 0, Batch(c, rows)) for c in (immediate, deferred)]
            self.assertTrue(torch.equal(*answers))

        def commit(slots, lengths):
            for c in (immediate, deferred):
                c.commit(slots, lengths)

        run([(0, 0, 5, False), (1, 0, 3, False)])
        run([(0, 5, 3, True), (1, 3, 2, True)])
        commit([0, 1], [1, 2])
        Batch(deferred, [(1, 4, 1, False)], draft=True)
        self.assertEqual(deferred.pending, [1, 2])
        run([(0, 6, 3, True)])
        commit([0], [2])
        run([(1, 5, 1, False), (0, 8, 3, True)])
        commit([0], [3])
        run([(0, 11, 1, False), (1, 6, 1, False)])
        self.assertTrue(torch.equal(immediate.state[0], deferred.state[0]))
        self.assertTrue(torch.equal(immediate.conv[0], deferred.conv[0]))
        run([(1, 7, 3, True)])
        commit([1], [1])
        for c in (immediate, deferred):
            c.release(1)
            self.assertEqual(c.acquire(128), 1)
        run([(1, 0, 2, False)])
        self.assertTrue(torch.equal(immediate.state[0], deferred.state[0]))

    def test_nine_position_gdn_trial_commits_only_the_accepted_prefix(self):
        cache = HybridCache(2, 128, 8, 16, self.device, defer_gdn=True, single_verify=9)
        weight = self.rand(8192, 4, scale=.3)
        a, dt, norm = -torch.rand(32, device=self.device), self.rand(32), self.rand(128).float()
        def run(x, rows):
            return ops.gdn(x, weight, a, dt, norm, cache, 0, Batch(cache, rows))
        for accepted in (1, 7, 9):
            trial, ordinary = (cache.acquire(128) for _ in range(2))
            x = self.rand(10, 12352, scale=.6)
            run(x[:9], [(trial, 0, 9, True)])
            cache.commit([trial], [accepted])
            run(x[:accepted], [(ordinary, 0, accepted, False)])
            output = run(x[-1:].repeat(2, 1), [(trial, accepted, 1, False), (ordinary, accepted, 1, False)])
            self.assertTrue(torch.equal(output[0], output[1]))
            self.assertTrue(torch.equal(cache.state[0, trial], cache.state[0, ordinary]))
            self.assertTrue(torch.equal(cache.conv[0, trial], cache.conv[0, ordinary]))
            cache.release(trial)
            cache.release(ordinary)

    def test_draft_vocabulary_selection_scoring_and_ties(self):
        vocab, prefix = 752, 17
        logits = self.rand(5, vocab)
        rows = torch.tensor([3, 0, 2], device=self.device)
        candidates = ops.draft_candidates(logits, rows, prefix)
        reference = torch.stack([i + logits[rows, i:i + 256].argmax(1)
                                 for i in range(prefix, vocab, 256)], 1)
        self.assertTrue(torch.equal(candidates, reference))
        weight = self.rand(vocab, 4096)
        hidden = torch.zeros((3, 4096), device=self.device, dtype=weight.dtype)
        hidden[1, 27] = 1
        hidden[2, 41] = 1
        weight[reference[2, -1], 41] = 12
        full = F.linear(hidden, weight)
        ids = torch.cat((torch.arange(prefix, device=self.device).expand(3, -1), reference), 1)
        expected = ids.gather(1, full.gather(1, ids).argmax(1, keepdim=True)).flatten()
        result = ops.score_draft_candidates(hidden, weight, candidates, full[:, :prefix])
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual(result[0].item(), 0)
        self.assertEqual(result[2].item(), reference[2, -1].item())


if __name__ == "__main__":
    unittest.main()
