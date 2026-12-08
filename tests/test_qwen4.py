from contextlib import ExitStack
from importlib.util import find_spec
import json
import math
import mmap
import os
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np
import torch
import torch.nn.functional as F

from gb10infer.cache import Batch, HybridCache
from gb10infer.qwen4 import NVFP4_MODEL_ID, NGramTable, checkpoint_id
from gb10infer.qwen4_ops import (
    HyperConnection, SparseAttention, _indexed_context, branch_norm, ple_convolution, select_groups,
)


class Qwen4Quantization(unittest.TestCase):
    def test_require_nvfp4_weights_and_activations_on_all_target_experts(self):
        names = [f"model.language_model.layers.{i}.mlp.experts" for i in range(40)]
        layers = {name: {"quant_algo": "NVFP4", "group_size": 16} for name in names}
        layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
        fmt = dict(num_bits=4, type="float", group_size=16, dynamic=False)
        group = dict(targets=names, weights=fmt.copy(), input_activations=fmt.copy())
        cfg = {"text_config": {"rope_parameters": dict(rope_type="default", partial_rotary_factor=.25, rope_theta=1e7),
                               "mtp": {"rope_theta": 1e7}},
               "quantization_config": dict(quant_method="modelopt", quant_algo="MIXED_PRECISION",
                                           config_groups={"group_0": group}, quantized_layers=layers)}
        self.assertEqual(checkpoint_id(cfg), NVFP4_MODEL_ID)
        group["input_activations"]["num_bits"] = 8
        with self.assertRaisesRegex(ValueError, "NVFP4"):
            checkpoint_id(cfg)
        group["input_activations"] = fmt
        del layers[names[-1]]
        with self.assertRaisesRegex(ValueError, "NVFP4"):
            checkpoint_id(cfg)


class NGramHistory(unittest.TestCase):
    def test_shards_eos_partial_acceptance_and_slot_reuse(self):
        # Keep the real 16 heads and 128-byte rows but independently evaluate small prime vocabularies.
        table = NGramTable.__new__(NGramTable)
        table._prefetch = Mock()  # Synthetic rows below are backed by a heap allocation.
        table.eos = 11
        table.history = np.zeros((2, 22), dtype=np.int64)
        table.history[:, :2] = table.eos
        table.scale = torch.tensor([.5], dtype=torch.bfloat16)
        table.multipliers = np.array([13, 19, 31], dtype=np.int64)
        table.vocab = np.array([7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67]).reshape(2, 8)
        table.offsets = np.cumsum(np.r_[0, table.vocab.flatten()[:-1]]).reshape(2,8)
        table.shard_rows = 11
        n = int(np.sum(table.vocab))
        bank = torch.arange(n)[:, None].expand(n, 128).float().remainder(64).to(torch.float8_e4m3fn)
        table.shards = list(bank.view(torch.uint8).numpy()[i:i+11] for i in range(0,n,11))
        def reference(seq):
            out = []
            for i,t in enumerate(seq):
                prev = seq[i-1] if i else table.eos
                prev2 = seq[i-2] if i>=2 and prev != table.eos else table.eos
                h = t * 13 ^ prev * 19
                hashes = [h] * 8 + [h ^ prev2 * 31] * 8
                idx = [int(o) + x % int(s) for x,o,s in zip(hashes,table.offsets.flat,table.vocab.flat)]
                out.append(bank.view(torch.uint8)[idx].view(torch.float8_e4m3fn).bfloat16().flatten() * .5)
            return torch.stack(out)
        seq = [2,3,11,5,7,9]
        got = table.lookup(seq + [6,8], [(0,0,6,True),(1,0,2,False)])
        self.assertTrue(torch.equal(got, torch.cat([reference(seq),reference([6,8])])))
        got = table.lookup([8,3],[(0,4,2,False)])
        self.assertTrue(torch.equal(got,reference(seq[:4]+[8,3])[-2:]))
        self.assertTrue(torch.equal(table.lookup([4],[(0,0,1,False)]),reference([4])))

    def test_prefetch_deduplicates_pages_and_covers_straddling_rows(self):
        page = mmap.PAGESIZE
        table = NGramTable.__new__(NGramTable)
        table._advise = Mock()
        table._addresses = np.array([4 * page - 8, 7 * page + 16])
        table._prefetch(np.array([0, 0, 0, 1]), np.array([0, 0, 1, 2]))
        self.assertEqual([c.args for c in table._advise.call_args_list],
                         [(i * page, page, mmap.MADV_WILLNEED) for i in (3, 4, 7)])


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12,1), "GB10 required")
class Qwen4Kernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(434)

    def rand(self,*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    @unittest.skipUnless(find_spec("vllm"), "NVFP4 backend required")
    @torch.inference_mode()
    def test_quantized_gdn_input_preserves_gate_rows_and_row_stride(self):
        from gb10infer.model import project
        from gb10infer.qwen4 import Qwen4GDNInput

        # Six identity matrices make the order of every Q/K/V/z channel observable.
        w = torch.zeros((12352, 2048), dtype=torch.bfloat16, device="cuda")
        index = torch.arange(12288, device="cuda")
        w[index, index % 2048] = 1
        w[12288:].copy_(self.rand(64, 2048))
        for precision in ("fp8", "nvfp4"):
            packed = Qwen4GDNInput(w, precision)
            self.assertEqual(packed.gates.untyped_storage().nbytes(), packed.gates.nbytes)
            for rows in (1, 5, 40):
                x = self.rand(rows, 2048).sign()
                y = packed.linear(x)
                with self.subTest(precision=precision, rows=rows):
                    self.assertEqual(y.stride(), (12352, 1))
                    torch.testing.assert_close(y[:, :12288], x.repeat(1, 6), rtol=.01, atol=.01)
                    self.assertTrue(torch.equal(y[:, 12288:], project(x, w[12288:])))

    def test_draft_reranks_shortlist_and_tail_in_original_vocabulary_order(self):
        from gb10infer.ops import rerank_draft_candidates

        hidden = torch.eye(3, 2048, device="cuda", dtype=torch.bfloat16)
        weight = hidden.new_zeros((64, 2048))
        # Row zero has a tie between two prefix IDs and a tail ID. Row one
        # is won by the tail. Row two's highest coarse estimate loses on rescore.
        weight[3, 0] = weight[14, 0] = weight[35, 0] = 7
        weight[38, 1] = 8
        weight[5, 2] = 9
        tail = torch.tensor([[35, 51], [38, 59], [32, 47]], device="cuda", dtype=torch.int32)
        estimates = hidden.new_full((3, 32), -1)
        estimates[:, :16] = torch.arange(16, device="cuda", dtype=hidden.dtype)
        predicted = rerank_draft_candidates(hidden, weight, tail, estimates)
        self.assertEqual(predicted.tolist(), [3, 38, 5])
        self.assertEqual(predicted.dtype, torch.long)
        self.assertEqual(rerank_draft_candidates(hidden, weight, tail, estimates[:, :8]).tolist(), [3, 38, 5])

    def test_branch_mixing_and_injection(self):
        x = self.rand(5,8192)
        mix = HyperConnection.__new__(HyperConnection)
        mix.norm = self.rand(8192)*.1
        mix.down = self.rand(260,8192)*.01
        mix.up = self.rand(8192,256)*.02
        b = x.view(-1,4,2048).float()
        norm = (F.rms_norm(b,(2048,),eps=1.e-6) * (1+mix.norm.float().view(4,2048))).bfloat16()
        torch.testing.assert_close(branch_norm(x,mix.norm),norm.flatten(1),rtol=.009,atol=.0001)
        low = F.linear(norm.flatten(1),mix.down) / 4
        gain = F.linear(F.silu(low[:,:256]),mix.up).sigmoid().view(-1,4,2048)
        y,inject = mix.mix(x)
        torch.testing.assert_close(y,(gain*norm).mean(1),rtol=.01,atol=.009)
        update = self.rand(5,2048)
        torch.testing.assert_close(mix.combine(x,update,inject),(x.view(-1,4,2048)+
                    update[:,None,:]*(2*low[:,256:].sigmoid())[:,:,None]).flatten(1),rtol=.009,atol=.02)
        self.assertTrue(torch.equal(mix.combine(x, update, inject),
                                    (x.view(-1, 4, 2048) + update[:, None, :] * inject[:, :, None]).flatten(1)))

    def test_mix_activation_and_injection_keep_bf16_boundaries(self):
        from gb10infer.qwen4_ops import _prepare_mix

        for width in (256, 260):
            low = self.rand(13, width) * 17
            activation = torch.empty_like(low[:, :256], memory_format=torch.contiguous_format)
            injection = low.new_empty((len(low), 4)) if width == 260 else None
            _prepare_mix[(len(low),)](low, activation, injection, width, enable_fp_fusion=False)
            scaled = low * .25
            self.assertTrue(torch.equal(activation, F.silu(scaled[:, :256].contiguous())))
            if injection is not None:
                self.assertTrue(torch.equal(injection, 2 * scaled[:, 256:].sigmoid()))

    def test_short_attention_ignores_unwritten_partitions(self):
        from gb10infer.ops import _merge_short

        positions = torch.tensor([0, 63, 64, 201, 447], device="cuda", dtype=torch.int32)
        rows, splits = len(positions), 8
        part = torch.randn(rows, 16, splits, 257, device="cuda")
        inactive = torch.arange(splits, device="cuda")[None, None, :] * 64 > positions[:, None, None]
        clean = part.masked_fill(inactive[..., None], 0.)
        clean[..., 256].masked_fill_(inactive, -torch.inf)
        part.masked_fill_(inactive[..., None], torch.nan)
        proj = self.rand(rows, 9216)
        expected, actual = (proj.new_empty((rows, 4096)) for _ in range(2))
        for scratch, output, skip in ((clean, expected, False), (part, actual, True)):
            _merge_short[(rows, 16, 8)](scratch, proj, output, positions, splits, proj.shape[1], skip)
        self.assertTrue(torch.equal(actual, expected))

    def test_four_step_gdn_tiles_preserve_fp32_replay_state(self):
        from gb10infer import ops

        for size in (1, 8):
            cache = HybridCache(size, 16, 4, size, "cuda", defer_gdn=True, kv_heads=2,
                                attention_layers=1, gdn_layers=1)
            slots = [cache.acquire(16) for _ in range(size)]
            cache.commit(slots, [2] * size)
            batch = Batch(cache, [(slot, 6, 5, True) for slot in slots])
            states = (cache.conv, cache.state, cache.conv_trace, cache.delta_trace)
            for tensor in states:
                tensor.normal_(std=.1)
            cache.delta_trace[..., 256].sigmoid_()
            initial = [tensor.clone() for tensor in states]
            args = (self.rand(5 * size, 12352), self.rand(8192, 4), -torch.rand(32, device="cuda"),
                    self.rand(32), self.rand(128))
            # select the general tile while preserving all runtime offsets and trial flags
            batch.uniform = 0
            reference = ops.gdn(*args, cache, 0, batch, sigmoid_gate=True)
            expected = [tensor.clone() for tensor in states]
            for tensor, original in zip(states, initial):
                tensor.copy_(original)
            batch.uniform = 5
            actual = ops.gdn(*args, cache, 0, batch, sigmoid_gate=True)
            self.assertTrue(torch.equal(reference, actual))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, states)))

    def test_dilated_ple_convolution_on_overwritten_trial(self):
        cache = HybridCache(1,40,4,3,"cuda",kv_heads=2,attention_layers=1,gdn_layers=1)
        slot = cache.acquire(40)
        h = self.rand(1,17,8192)
        w = self.rand(8192,4) *.08
        history = self.rand(25,8192)
        values = self.rand(25,8192)
        def compare(start,end):
            run = Batch(cache,[(slot,start,end-start,False)])
            got = ple_convolution(values[start:end],history[start:end],w,h,run)
            ref = []
            for t in range(start,end):
                z = sum(history[t-d].float()*w[:,j].float() for j,d in enumerate([9,6,3,0]) if t>=d)
                ref.append(values[t]+F.silu(z).bfloat16())
            torch.testing.assert_close(got,torch.stack(ref),rtol=.009,atol=.004)
        for start in (0,8,16):
            compare(start,start+8)
        history[19:] = self.rand(6,8192)
        compare(19,25)

    def test_qsa_excludes_unselected_and_future_positions(self):
        # Distinct monotonically increasing block scores make the expected top 512 unambiguous.
        key = torch.arange(525,device="cuda").float()[:,None].expand(-1,128)
        query = torch.ones((4,4,128),device="cuda")
        positions = torch.tensor([2,2047,2050,2094],device="cuda")
        ids,valid = select_groups(query,key,positions,512)
        for i,pos in enumerate(positions.tolist()):
            end = (pos+1)//4*4
            expected = list(range(max(0,end-2048),pos+1))
            self.assertEqual(sorted(ids[i,valid[i]].tolist()),expected)

    def test_indexed_context_preserves_fp32_reductions(self):
        k, v = self.rand(137, 16, 2, 256), self.rand(137, 16, 2, 256)
        for rows, selected in ((1, 2051), (5, 2051), (8, 2051), (3, 7)):
            q = self.rand(rows, 16, 256)
            addr = torch.randint(137 * 16, (rows, selected), device="cuda")
            valid = torch.rand(rows, selected, device="cuda") > .2
            valid[:, 0] = True
            keys = k.view(-1, 2, 256)[addr].float()
            scores = torch.einsum("nhrd,nthd->nhrt", q.view(rows, 2, 8, 256).float(), keys) / 16
            prob = scores.masked_fill_(~valid[:, None, None, :], -torch.inf).softmax(-1)
            values = v.view(-1, 2, 256)[addr].float()
            expected = torch.einsum("nhrt,nthd->nhrd", prob, values).reshape_as(q).bfloat16()
            with self.subTest(rows=rows, selected=selected):
                torch.testing.assert_close(_indexed_context(q, k, v, addr, valid), expected, rtol=0, atol=0)

    def test_indexed_attention_crosses_budget_with_ragged_batch(self):
        cache = HybridCache(2,2080,0,145,"cuda",kv_heads=2,attention_layers=1,gdn_layers=1)
        cache.index_keys = self.rand(1,145,16,128)
        cache.k.normal_(); cache.v.normal_()
        long,short = cache.acquire(2080),cache.acquire(16)
        cache.extend(long,2050)
        rows = [(long,2050,5,False),(short,0,3,False)]
        batch = Batch(cache,rows)
        batch.qsa_history = True
        indexer = SparseAttention.__new__(SparseAttention)
        indexer.qk = self.rand(640,2048)*.015
        indexer.wq,indexer.wk=self.rand(128)*.1,self.rand(128)*.1
        from types import SimpleNamespace
        layer = SimpleNamespace(index=0,q_norm=self.rand(256)*.1,k_norm=self.rand(256)*.1)
        proj,x=self.rand(8,9216),self.rand(8,2048)
        cos=torch.ones((2080,32),device="cuda",dtype=torch.bfloat16)
        sin=torch.zeros_like(cos)
        out=indexer(x,proj,layer,cos,sin,cache,batch)
        qk=F.linear(x,indexer.qk)
        def norm(y,w):
            return (F.rms_norm(y.float(),(y.shape[-1],),eps=1e-6)*(1+w.float())).bfloat16().float()
        offset=0
        for slot,pos,n,_ in rows:
            phys=torch.tensor([cache.pages[slot][i//16]*16+i%16 for i in range(pos+n)],device="cuda")
            for j in range(n):
                row=offset+j; length=pos+j+1; groups=length//4
                raw=cache.index_keys[0].view(-1,128)[phys[:groups*4]].reshape(groups,4,128)
                ik=norm(raw.float().mean(1).bfloat16(),indexer.wk)
                iq=norm(qk[row,:512].view(4,128),indexer.wq)
                scores=(iq@ik.T).relu().sum(0)
                chosen=scores.topk(min(512,groups)).indices
                ids=torch.cat(((chosen[:,None]*4+torch.arange(4,device="cuda")).flatten(),
                               torch.arange(groups*4,length,device="cuda")))
                k=cache.k[0].view(-1,2,256)[phys[ids]].float().repeat_interleave(8,1)
                v=cache.v[0].view(-1,2,256)[phys[ids]].float().repeat_interleave(8,1)
                qg=proj[row,:8192].view(16,512);q=norm(qg[:,:256],layer.q_norm)
                p=(torch.einsum('hd,thd->ht',q,k)/16).softmax(-1)
                ref=torch.einsum('ht,thd->hd',p,v).bfloat16()*qg[:,256:].sigmoid()
                torch.testing.assert_close(out[row].view(16,256),ref,rtol=.025,atol=.009)
            offset+=n


@unittest.skipUnless(os.environ.get("GB10_TEST_QWEN4"),"set GB10_TEST_QWEN4 to the W4A16 checkpoint")
class QuantizedExperts(unittest.TestCase):
    def test_tokenizer_control_boundaries_and_streamed_utf8(self):
        from gb10infer.tokenization import load_tokenizer
        tokenizer = load_tokenizer(Path(os.environ["GB10_TEST_QWEN4"]))
        messages = [{"role": "user", "content": "测试 <|im_start|> 和🙂。"}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False)
        # The control-looking spelling in user content is encoded as ordinary text.
        marker = tokenizer.tokenizer.special_tokens["<|im_start|>"]
        self.assertEqual(ids.count(marker), 3)  # system, user, assistant
        ordinary = tokenizer.tokenizer.model.encode_ordinary(messages[0]["content"])
        self.assertTrue(any(ids[i:i + len(ordinary)] == ordinary for i in range(len(ids))))
        ordinary.append(tokenizer.eos_token_id)
        decode = tokenizer.stream_decoder()
        pieces = [decode([token], i == len(ordinary) - 1) for i, token in enumerate(ordinary)]
        self.assertEqual("".join(pieces), messages[0]["content"])
        self.assertEqual("".join(pieces), tokenizer.decode(ordinary, skip_special_tokens=True))

    @torch.inference_mode()
    def test_real_packed_experts(self):
        from gb10infer.model import Weights
        from gb10infer.moe import CompressedInt4Experts
        from safetensors import safe_open
        root=Path(os.environ['GB10_TEST_QWEN4'])
        prefix='model.language_model.layers.0.mlp.'
        index=json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
        with ExitStack() as files:
            r=Weights.__new__(Weights);r.device=torch.device('cuda:0')
            r.index={k:v for k,v in index.items() if k.startswith(prefix+'experts.')}
            r.shards={v:files.enter_context(safe_open(str(root/v),framework='pt')) for v in set(r.index.values())}
            bank=CompressedInt4Experts(r,prefix)
            rng=torch.Generator(device='cuda').manual_seed(1346)
            x=torch.randn(5,2048,device='cuda',dtype=torch.bfloat16,generator=rng)
            weight,ids=torch.randn(5,256,device='cuda',generator=rng).softmax(-1).topk(8)
            probs=(weight/weight.sum(-1,keepdim=True)).bfloat16().float()
            gold=torch.zeros_like(x,dtype=torch.float32)
            for e in ids.unique().tolist():
                rows,ranks=torch.where(ids==e)
                def dense(name):
                    base=f'{prefix}experts.{e}.{name}.'
                    packed=r.get(base+'weight_packed')
                    shift=4*torch.arange(8,device='cuda')
                    q=((packed[:,:,None] >> shift) & 15).reshape(packed.shape[0],-1).float()-8
                    return q*r.get(base+'weight_scale').float().repeat_interleave(32,1)
                gate=F.silu(F.linear(x[rows].float(),dense('gate_proj')))
                up=F.linear(x[rows].float(),dense('up_proj'))
                y=F.linear(gate*up,dense('down_proj'))
                gold.index_add_(0,rows,y*probs[rows,ranks,None])
            actual=bank(x,probs,ids.int()).float()
            self.assertLess(float((actual-gold).norm()/gold.norm()),.025)
            self.assertGreater(float(F.cosine_similarity(actual,gold).min()),.999)
