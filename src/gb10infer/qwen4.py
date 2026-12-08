"""Text inference for Qwen4-35B-A3B with four-bit experts and a file-backed FP8 n-gram table."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
import ctypes
import json
import math
import mmap
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from flashinfer.norm import gemma_rmsnorm

from . import ops
from .cache import PAGE
from .model import AttentionLayer, FP8Weight, ModelRunner, Weights, attention_layout, project
from .moe import CompressedInt4Experts, SparseMoE, TPInt4Experts
from .nvfp4 import NVFP4A4Weight, NVFP4A16Weight
from .qwen4_ops import HyperConnection, SparseAttention, branch_norm, ple_convolution


MODEL_ID = "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE"
NVFP4_MODEL_ID = "ProCreations/Qwen4-35B-A3B-NVFP4"


def checkpoint_id(config):
    quant = config.get("quantization_config", {})
    c = config["text_config"]
    rope = c["rope_parameters"]
    if (not c.get("norm_topk_prob", True) or rope["rope_type"] != "default" or rope["partial_rotary_factor"] != .25
            or c.get("mtp", {}).get("rope_theta") != rope["rope_theta"]):
        raise ValueError("unsupported Qwen4 routing, rotary embedding or MTP configuration")
    groups = list(quant.get("config_groups", {}).values())
    if quant.get("quant_method") == "modelopt":
        targets = {f"model.language_model.layers.{i}.mlp.experts" for i in range(40)}
        group = next((g for g in groups if set(g.get("targets", [])) == targets), {})
        expected = {"num_bits": 4, "type": "float", "group_size": 16, "dynamic": False}
        layers = quant.get("quantized_layers", {})
        ple = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        if (quant.get("quant_algo") != "MIXED_PRECISION"
                or any(layers.get(t) != {"quant_algo": "NVFP4", "group_size": 16} for t in targets)
                or set(layers) != targets | {ple} or layers.get(ple, {}).get("quant_algo") != "FP8"
                or any((group.get(key) or {}).get(k) != v for key in ("weights", "input_activations")
                       for k, v in expected.items())):
            raise ValueError("Qwen4 requires calibrated group-16 NVFP4 routed experts and an FP8 PLE table")
        return NVFP4_MODEL_ID
    valid = (quant.get("quant_method") == "compressed-tensors" and quant.get("format") == "pack-quantized"
             and len(groups) == 1 and groups[0].get("input_activations") is None)
    weight = groups[0].get("weights", {}) if valid else {}
    expected = {"num_bits": 4, "type": "int", "symmetric": True, "strategy": "group", "group_size": 32}
    if (not valid or any(weight.get(k) != v for k, v in expected.items()) or weight.get("actorder")
            or c.get("ple_embedding_dtype") != "float8_e4m3fn"):
        raise ValueError("Qwen4 requires group-32 symmetric packed INT4 experts and an FP8 PLE table")
    return MODEL_ID


class NGramTable:
    def __init__(self, reader, prefix, slots, max_len, eos, *, budget=512, remote_reader=False, ple_gather_fn=None):
        self.eos = eos
        self.remote_reader = remote_reader
        self.ple_gather_fn = ple_gather_fn
        table = prefix + "ngram_embedding."
        self.scale = reader.get(table + "weight_scale")
        self._u8_gpu = torch.empty((budget, 2048), dtype=torch.uint8, device=self.scale.device)
        if remote_reader:
            # Rank 0 receives FP8 PLE rows from rank 1 over RDMA without touching local 20 GiB PLE shards.
            self.shards = None
            return
        self.history = np.empty((slots, max_len + 2), dtype=np.int64)
        self.history[:, :2] = eos
        self.multipliers = reader.tensor(prefix + "layer_multipliers").numpy()
        self.vocab = reader.tensor(prefix + "ngram_heads_vocab_sizes").numpy().reshape(2, 8)
        self.offsets = reader.tensor(prefix + "ngram_heads_offsets").numpy().reshape(2, 8)
        # safetensors exposes the file mapping. Read just the 16 selected 128-byte rows per token.
        self.shards = []
        for i in range(128):
            mapped = reader.tensor(f"{table}shard_{i}.weight")
            if mapped.dtype != torch.float8_e4m3fn or mapped.ndim != 2 or mapped.shape[1] != 128:
                raise ValueError("unsupported Qwen4 FP8 PLE shard")
            self.shards.append(mapped.view(torch.uint8).numpy())
        self.shard_rows = len(self.shards[0])
        if any(len(s) != self.shard_rows for s in self.shards) or self.offsets[-1,-1] + self.vocab[-1,-1] > 128*self.shard_rows:
            raise ValueError("inconsistent Qwen4 PLE vocabulary or shard ranges")
        self._advise = ctypes.CDLL(None).madvise
        self._advise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self._addresses = np.array([s.ctypes.data for s in self.shards], dtype=np.int64)
        self._ptrs_t = torch.from_numpy(self._addresses)
        self._shard_bytes_t = torch.tensor([s.nbytes for s in self.shards], dtype=torch.int64)
        self._model_path = getattr(reader, "path", None)
        self._ple_files = sorted({reader.index[f"{table}shard_{i}.weight"] for i in range(128)}) if self._model_path is not None else []
        self._u8_host = torch.empty((budget, 2048), dtype=torch.uint8, pin_memory=True) if ple_gather_fn is not None else None
        for address, shard in zip(self._addresses.tolist(), self.shards):
            page = address - address % mmap.PAGESIZE
            self._advise(page, address + shard.nbytes - page, mmap.MADV_RANDOM)
        self._ple_warmed = False
        self._ple_slow_streak = 0

    def start_warming(self):
        """Sequentially read PLE safetensors into Linux page cache in the background when RAM allows."""
        if self.remote_reader or self.ple_gather_fn is None or not self._ple_files:
            return
        if os.environ.get("GB10_PLE_WARM_CACHE", "1") != "1":
            return
        try:
            avail_kb = 0
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
                        break
            if avail_kb < 32 * 1024 * 1024:
                return
        except OSError:
            return
        files = [str(self._model_path / fname) for fname in self._ple_files]

        def _read_one(fpath):
            buf = bytearray(4 * 1024 * 1024)
            fd = os.open(fpath, os.O_RDONLY)
            try:
                while os.readv(fd, [buf]):
                    pass
            finally:
                os.close(fd)

        def _warm():
            try:
                with ThreadPoolExecutor(max_workers=4) as ex:
                    list(ex.map(_read_one, files))
                self._ple_warmed = True
                self._ple_slow_streak = 0
            except OSError:
                pass

        threading.Thread(target=_warm, name="ple-warm", daemon=True).start()

    def _compute_indices(self, ids, rows):
        indices = []
        offset = 0
        # The absolute positions overwrite rejected draft tokens and isolate reused slots.
        for slot, pos, length, _ in rows:
            history = self.history[slot]
            history[pos+2:pos+2+length] = ids[offset:offset+length]
            prev = history[pos+1:pos+1+length]
            older = np.where(prev == self.eos, self.eos, history[pos:pos+length])
            bigram = history[pos+2:pos+2+length] * self.multipliers[0] ^ prev * self.multipliers[1]
            trigram = bigram ^ older * self.multipliers[2]
            hashes = np.stack((bigram, trigram), 1)[:, :, None]
            indices.append((hashes % self.vocab + self.offsets).reshape(-1))
            offset += length
        return np.concatenate(indices)

    def _prefetch(self, owners, local):
        # The tensors keep the safetensors mappings alive. Submit all the distinct
        # file pages before the first demand read, including rows that straddle pages.
        address = self._addresses[owners] + local * 128
        first = address // mmap.PAGESIZE
        last = (address + 127) // mmap.PAGESIZE
        pages = np.unique(np.concatenate((first, last[first != last])))
        for page in (pages * mmap.PAGESIZE).tolist():
            self._advise(page, mmap.PAGESIZE, mmap.MADV_WILLNEED)

    def lookup_u8(self, ids, rows):
        indices = self._compute_indices(ids, rows)
        n = len(ids)
        gather_fn = getattr(self, "ple_gather_fn", None)
        if gather_fn is not None:
            out_host = self._u8_host[:n]
            warmed = getattr(self, "_ple_warmed", False)
            t0 = time.perf_counter() if (warmed and n >= 8) else 0.0
            gather_fn(self._ptrs_t, self.shard_rows, torch.from_numpy(indices), out_host, not warmed)
            if warmed and n >= 8:
                if (time.perf_counter() - t0) > 0.015:
                    self._ple_slow_streak += 1
                    if self._ple_slow_streak >= 3:
                        self._ple_warmed = False
                else:
                    self._ple_slow_streak = 0
            out_gpu = self._u8_gpu[:n]
            out_gpu.copy_(out_host, non_blocking=True)
            return out_gpu
        owners, local = np.divmod(indices, self.shard_rows)
        self._prefetch(owners, local)
        data = np.empty((len(indices), 128), dtype=np.uint8)
        for owner in np.unique(owners):
            selected = np.flatnonzero(owners == owner)
            data[selected] = self.shards[owner][local[selected]]
        u8_gpu = getattr(self, "_u8_gpu", None)
        if u8_gpu is not None and n <= len(u8_gpu):
            out_gpu = u8_gpu[:n]
            out_gpu.copy_(torch.from_numpy(data).reshape(n, 2048))
            return out_gpu
        return torch.from_numpy(data).reshape(n, 2048).to(self.scale.device)

    def lookup(self, ids, rows):
        packed = self.lookup_u8(ids, rows).view(torch.float8_e4m3fn)
        return packed.bfloat16() * self.scale


class PLE:
    def __init__(self, reader, prefix, cache, max_len, budget, eos, *, remote_reader=False, ple_gather_fn=None):
        self.table = NGramTable(reader, prefix + "ple_embedding.", cache.max_seqs, max_len, eos,
                                budget=budget, remote_reader=remote_reader, ple_gather_fn=ple_gather_fn)
        self.proj = reader.packed([prefix + "key_proj.weight", prefix + "value_proj.weight"])
        self.key_norm = reader.get(prefix + "norm_key.weight")
        self.query_norm = reader.get(prefix + "norm_query.weight")
        self.conv_norm = reader.get(prefix + "norm_conv.weight")
        self.conv = reader.get(prefix + "conv1d.weight").view(8192, 4)
        # Hold all input rows plus nine preceding tokens for the dilated four-tap convolution.
        self.history = self.conv.new_empty((cache.max_seqs, 9 + max(budget, cache.trace_depth), 8192))
        self.inputs = self.conv.new_empty((budget, 2048))

    def __call__(self, streams, batch):
        key, values = project(self.inputs[:len(streams)], self.proj).split((8192, 2048), -1)
        normalized_keys = branch_norm(key, self.key_norm).view(-1, 4, 2048)
        normalized_queries = branch_norm(streams, self.query_norm).view(-1, 4, 2048)
        dot = (normalized_keys * normalized_queries).sum(-1) / math.sqrt(2048)
        gate = (dot.sign() * dot.abs().clamp_min(1.e-6).sqrt()).sigmoid()
        gated = (values[:, None, :] * gate[:, :, None]).flatten(1)
        convolved = ple_convolution(gated, branch_norm(gated, self.conv_norm), self.conv, self.history, batch)
        return streams + convolved


class Qwen4GDNInput:
    """Quantize the QKV and z rows, keeping the recurrent b/a gates in BF16."""

    def __init__(self, weight, precision):
        if weight.shape not in ((12352, 2048), (6176, 2048)) or weight.dtype != torch.bfloat16:
            raise ValueError("unsupported Qwen4 GDN input projection")
        pack = {"fp8": FP8Weight, "nvfp4": NVFP4A4Weight, "w4a16": NVFP4A16Weight}[precision]
        main_rows = 12288 if weight.shape[0] == 12352 else 6144
        self.main = pack(weight[:main_rows])
        self.gates = weight[main_rows:].clone()

    def linear(self, x):
        return torch.cat((self.main.linear(x), project(x, self.gates)), dim=-1)


class Qwen4Layer(AttentionLayer):
    def __init__(self, reader, prefix, kind, index, expert_type, *, gdn_input="bf16", tp_rank=None,
                 parallel=None, linear_w4a16="off", side_stream=None):
        super().__init__(reader, prefix, kind, index, tp_rank=tp_rank)
        if kind == "linear_attention" and gdn_input != "bf16":
            self.proj = Qwen4GDNInput(self.proj, gdn_input)
        elif kind == "linear_attention" and linear_w4a16 in ("gdn", "all"):
            self.proj = Qwen4GDNInput(self.proj, "w4a16")
        if linear_w4a16 == "all":
            if kind == "full_attention":
                self.proj = NVFP4A16Weight(self.proj)
            self.out = NVFP4A16Weight(self.out)
        self.attn_mix = HyperConnection(reader, prefix + "attn_hyper_connection.", parallel=parallel,
                                        quantize_w4a16=(linear_w4a16 == "all"))
        self.mlp_mix = HyperConnection(reader, prefix + "mlp_hyper_connection.", parallel=parallel,
                                       quantize_w4a16=(linear_w4a16 == "all"))
        fused_router = parallel.fused_router if parallel is not None else None
        fused_router_sgate = parallel.fused_router_sgate if parallel is not None else None
        self.moe = SparseMoE(reader, prefix + "mlp.", expert_type=expert_type, tp_rank=tp_rank,
                             fused_router=fused_router, fused_router_sgate=fused_router_sgate,
                             side_stream=side_stream)
        if linear_w4a16 == "all":
            self.moe.shared_gate_up = NVFP4A16Weight(self.moe.shared_gate_up)
            self.moe.shared_down = NVFP4A16Weight(self.moe.shared_down)
        if kind == "full_attention":
            self.indexer = SparseAttention(reader, prefix + "self_attn.indexer.")


class Qwen4Runner(ModelRunner):
    def __init__(self, path, max_len, depth, cache, graphs, config, budget, draft_prefix, *, mtp_w4a16=False,
                 gdn_input="bf16"):
        self.cache, self.graph_mode = cache, graphs
        self.graphs, self.warmed = {}, set()
        self._target_pool = torch.cuda.graph_pool_handle() if graphs else None
        self._draft_pool = torch.cuda.graph_pool_handle() if graphs else None
        self._greedy_graphs, self._greedy_warmed = {}, set()
        self._greedy_pool = torch.cuda.graph_pool_handle() if graphs else None
        self._draft_tail_graphs, self._draft_tail_warmed = {}, set()
        self._draft_tail_pool = torch.cuda.graph_pool_handle() if graphs else None
        c = config["text_config"]
        expert_type = draft_expert_type = CompressedInt4Experts
        parallel = getattr(cache, "expert_parallel", None)
        self.parallel = parallel
        self.tp2 = parallel is not None and parallel.is_tp2
        leader = parallel is None or parallel.rank == 0
        tp_rank = parallel.rank if self.tp2 else None
        if parallel is not None:
            if self.tp2:
                if parallel.mode == "tp2_ep":
                    expert_type = draft_expert_type = partial(CompressedInt4Experts, expert_rank=parallel.rank)
                else:
                    fast_align = getattr(parallel, "fast_align_experts", None)
                    expert_type = draft_expert_type = partial(TPInt4Experts, tp_rank=parallel.rank, fast_align=fast_align)
            else:
                from .expert_parallel import ParallelInt4Experts
                expert_type = partial(ParallelInt4Experts, expert_rank=parallel.rank)
        w4a4 = config["quantization_config"]["quant_method"] == "modelopt"
        if w4a4:
            from .nvfp4_moe import NVFP4Experts
            expert_type, draft_expert_type = NVFP4Experts, partial(NVFP4Experts, draft=True)
        if max_len > c["max_position_embeddings"] or (depth and (c["mtp"]["num_hidden_layers"] != 1
                                                                or c["mtp"]["layer_types"] != ["full_attention"])):
            raise ValueError("unsupported Qwen4 context or MTP geometry")
        self.vocab_size = c["vocab_size"]
        self.vocab_split = self.vocab_size // 2
        self.vocab_offset = self.vocab_split * parallel.rank if self.tp2 else 0
        self.draft_head, self.draft_head_size = None, draft_prefix
        self.draft_prefix_head = None
        self.draft_prefix_offset = 0
        generation = json.loads((path / "generation_config.json").read_bytes())
        self.eos = set(generation["eos_token_id"]) | {c["eos_token_id"]}
        inv = c["rope_parameters"]["rope_theta"] ** (-torch.arange(0, 64, 2, device=cache.device).float() / 64)
        angle = torch.arange(max_len, device=cache.device).float()[:, None] * inv
        self.cos, self.sin = angle.cos().bfloat16(), angle.sin().bfloat16()
        if max_len > 2048:
            cache.index_keys = torch.empty((*cache.k.shape[:3], 128), device=cache.device, dtype=torch.bfloat16)
            cache.index_group_keys = torch.empty(
                (cache.k.shape[0], cache.max_seqs, max_len // 4, 128), device=cache.device, dtype=torch.bfloat16)
            cache.index_group_done = [[0] * cache.max_seqs for _ in range(cache.k.shape[0])]
        with ExitStack() as stack:
            reader = Weights(path, cache.device, stack)
            prefix = "model.language_model."
            self.embed = reader.get(prefix + "embed_tokens.weight")
            if self.tp2:
                lm_w = reader.tensor("lm_head.weight")
                self.head = lm_w[self.vocab_offset:self.vocab_offset + self.vocab_split].contiguous().to(cache.device)
                if depth and draft_prefix:
                    half_p = draft_prefix // 2
                    self.draft_prefix_offset = half_p * parallel.rank
                    if parallel.rank == 0:
                        prefix_w = self.head[:half_p]
                        self.draft_prefix_head = self.head
                    else:
                        prefix_w = lm_w[half_p:draft_prefix].contiguous().to(cache.device)
                        self.draft_prefix_head = prefix_w
                    if mtp_w4a16:
                        self.draft_head = NVFP4A16Weight(prefix_w)
            else:
                self.head = reader.get("lm_head.weight") if leader else None
                if w4a4 and depth and draft_prefix:
                    # CUTLASS needs aligned output channels. Discard the extra scores before top-k.
                    self.draft_head = NVFP4A4Weight(self.head[:math.ceil(draft_prefix / 128) * 128])
                elif leader and mtp_w4a16 and draft_prefix:
                    self.draft_head = NVFP4A16Weight(self.head[:draft_prefix])
            linear_w4a16 = os.environ.get("GB10_QWEN4_LINEAR_W4A16", "off").lower()
            hc_w4 = linear_w4a16 == "all"
            self.target_mix = HyperConnection(reader, prefix + "hyper_connection_mixer.", inject=False,
                                              parallel=parallel, quantize_w4a16=hc_w4)
            ple_remote_r0 = parallel is not None and parallel.ple_remote and parallel.rank == 0
            ple_gather_fn = parallel.ple_gather_u8 if (parallel is not None and not ple_remote_r0) else None
            self.ple = PLE(reader, prefix+"layers.1.ple.", cache, max_len, budget, c["eos_token_id"],
                           remote_reader=ple_remote_r0, ple_gather_fn=ple_gather_fn)
            self._moe_side_stream = torch.cuda.Stream(device=cache.device) if (self.tp2 and os.environ.get("GB10_MOE_DUAL_STREAM", "1") == "1") else None
            self.layers = []
            counts = {"linear_attention": 0, "full_attention": 0}
            for i, kind in enumerate(attention_layout(c)):
                self.layers.append(Qwen4Layer(reader, f"{prefix}layers.{i}.", kind, counts[kind], expert_type,
                                              gdn_input=gdn_input, tp_rank=tp_rank, parallel=parallel,
                                              linear_w4a16=linear_w4a16, side_stream=self._moe_side_stream))
                counts[kind] += 1
            if depth and (leader or self.tp2):
                self.draft_layers = [Qwen4Layer(reader, "mtp.layers.0.", "full_attention",
                                                counts["full_attention"], draft_expert_type, tp_rank=tp_rank,
                                                parallel=parallel, linear_w4a16=linear_w4a16,
                                                side_stream=self._moe_side_stream)]
                self.draft_mix = HyperConnection(reader, "mtp.hyper_connection_mixer.", inject=False,
                                                 parallel=parallel, quantize_w4a16=hc_w4)
                self.embed_norm = reader.get("mtp.pre_fc_norm_embedding.weight")
                self.hidden_norm = reader.get("mtp.pre_fc_norm_hidden.weight")
                self.fc_embed = reader.get("mtp.fc_embedding.weight")
                self.fc_hidden = reader.get("mtp.fc_hidden.weight")
        if parallel is not None and not ple_remote_r0:
            self.ple.table.start_warming()

    def forward(self, ids, batch, previous=None):
        if previous is None:
            host_ids = getattr(batch, "host_ids", None)
            n = len(ids)
            if self.parallel is not None and self.parallel.ple_remote:
                if self.parallel.rank == 1:
                    u8 = self.ple.table.lookup_u8(ids.tolist() if host_ids is None else host_ids, batch.rows)
                    self.parallel.send_to_peer(u8)
                else:
                    u8 = self.ple.table._u8_gpu[:n]
                    self.parallel.recv_from_peer(u8)
                dequant_fn = getattr(self.parallel, "ple_dequant_fp8_bf16", None)
                if dequant_fn is not None:
                    dequant_fn(u8, self.ple.table.scale, self.ple.inputs[:n])
                else:
                    self.ple.inputs[:n].copy_(u8.view(torch.float8_e4m3fn).bfloat16() * self.ple.table.scale)
            else:
                embeddings = self.ple.table.lookup(ids.tolist() if host_ids is None else host_ids, batch.rows)
                self.ple.inputs[:n].copy_(embeddings)
        batch.qsa_history = hasattr(self.cache, "index_keys") and any(
            self.cache.reserved[slot] * PAGE > 2048 for slot, _, _, _ in batch.rows)
        if batch.qsa_history:
            return self._forward(ids, batch, previous)
        return super().forward(ids, batch, previous)

    def _forward(self, ids, batch, previous, *, return_draft_norm=False):
        embed = F.embedding(ids, self.embed)
        if previous is None:
            streams = embed.repeat(1, 4)
            layers = self.layers
        else:
            tok = project(branch_norm(embed, self.embed_norm), self.fc_embed)
            h = gemma_rmsnorm(previous, self.hidden_norm, 1.e-6).view(-1, 2048)
            streams = (project(h, self.fc_hidden).view(-1, 4, 2048) + tok[:, None, :]).flatten(1)
            layers = self.draft_layers
        use_rdma = (self.tp2 and self.parallel.rdma is not None
                    and hasattr(self.parallel.rdma, "all_reduce_bf16_hc_combine_norm"))
        pre_norm = None
        draft_out_norm = None
        for i, layer in enumerate(layers):
            if previous is None and i == 1:
                streams = self.ple(streams, batch)
                pre_norm = None
            if pre_norm is not None:
                x, injection = layer.attn_mix.mix_pre_normed(*pre_norm)
                pre_norm = None
            else:
                x, injection = layer.attn_mix.mix(streams)
            proj = project(x, layer.proj)
            if layer.kind == "linear_attention":
                core = ops.gdn(proj, layer.conv, layer.decay, layer.bias, layer.gate_norm,
                               self.cache, layer.index, batch, sigmoid_gate=True)
            else:
                core = layer.indexer(x, proj, layer, self.cos, self.sin, self.cache, batch)
            if self.tp2:
                out_proj = project(core, layer.out)
                if use_rdma and getattr(layer.mlp_mix, "use_tp2", False):
                    streams, mn0, mn1 = self.parallel.all_reduce_bf16_hc_combine_norm(
                        out_proj, streams, injection, layer.mlp_mix.norm)
                    x, injection = layer.mlp_mix.mix_pre_normed(mn0, mn1)
                else:
                    streams = self.parallel.all_reduce_bf16_hc_combine(out_proj, streams, injection)
                    x, injection = layer.mlp_mix.mix(streams)
                if use_rdma and isinstance(layer.moe.experts, TPInt4Experts):
                    routed_raw, shared, gate = layer.moe.forward_local_raw(x)
                    fuse_next = (
                        i + 1 < len(layers)
                        and not (previous is None and i == 0)
                        and getattr(layers[i + 1].attn_mix, "use_tp2", False)
                        and self.parallel.moe_wire_bf16
                    )
                    fuse_draft_mix = (
                        return_draft_norm
                        and previous is not None
                        and i + 1 == len(layers)
                        and getattr(self.draft_mix, "use_tp2", False)
                        and self.parallel.moe_wire_bf16
                    )
                    if fuse_next:
                        streams, n0, n1 = self.parallel.all_reduce_moe_topk8_hc_combine_norm(
                            routed_raw, shared, gate, streams, injection, layers[i + 1].attn_mix.norm)
                        pre_norm = (n0, n1)
                    elif fuse_draft_mix:
                        streams, n0, n1 = self.parallel.all_reduce_moe_topk8_hc_combine_norm(
                            routed_raw, shared, gate, streams, injection, self.draft_mix.norm)
                        draft_out_norm = (n0, n1)
                    else:
                        streams = self.parallel.all_reduce_moe_topk8_hc_combine(
                            routed_raw, shared, gate, streams, injection)
                else:
                    routed, shared, gate = layer.moe.forward_local(x)
                    streams = self.parallel.all_reduce_moe_hc_combine(routed, shared, gate, streams, injection)
            else:
                streams = layer.attn_mix.combine(streams, project(core, layer.out), injection)
                x, injection = layer.mlp_mix.mix(streams)
                streams = layer.mlp_mix.combine(streams, layer.moe(x), injection)
        if return_draft_norm:
            return streams, draft_out_norm
        return streams

    def logits(self, hidden):
        return project(self.target_mix.mix(hidden)[0], self.head)

    def _greedy_and_logits_eager(self, hidden, need_full_logits):
        local_logits = self.logits(hidden)
        if not self.tp2:
            return local_logits, local_logits.argmax(-1)
        if need_full_logits:
            peer_logits = self.parallel.exchange_peer(local_logits)
            if self.parallel.rank == 0:
                full = torch.cat((local_logits, peer_logits), dim=-1)
                return full, full.argmax(-1)
            return local_logits, None
        local_val, local_idx = local_logits.max(dim=-1)
        global_idx = (local_idx + self.vocab_offset).to(torch.int32)
        pair = torch.stack((local_val.float().view(torch.int32), global_idx), dim=-1).contiguous()
        peer_pair = self.parallel.exchange_peer(pair)
        peer_val = peer_pair[:, 0].view(torch.float32)
        peer_idx = peer_pair[:, 1]
        local_f = local_val.float()
        take_local = (local_f > peer_val) | ((local_f == peer_val) & (global_idx < peer_idx))
        greedy = torch.where(take_local, global_idx, peer_idx).long()
        return local_logits, greedy

    def greedy_and_logits(self, hidden, need_full_logits, allow_capture=True):
        """Vocab-parallel LM head with CUDA Graph capture on greedy decode."""
        n = len(hidden)
        if not (self.tp2 and not need_full_logits and self.graph_mode
                and n in (1, 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 35, 40)):
            return self._greedy_and_logits_eager(hidden, need_full_logits)
        if n not in self._greedy_warmed:
            self._greedy_warmed.add(n)
            return self._greedy_and_logits_eager(hidden, False)
        if n not in self._greedy_graphs:
            if not allow_capture or len(self._greedy_graphs) >= 16:
                return self._greedy_and_logits_eager(hidden, False)
            static_h = hidden.clone()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._greedy_pool):
                out_logits, out_greedy = self._greedy_and_logits_eager(static_h, False)
            self._greedy_graphs[n] = (g, static_h, out_logits, out_greedy)
        g, static_h, out_logits, out_greedy = self._greedy_graphs[n]
        static_h.copy_(hidden)
        g.replay()
        return out_logits, out_greedy

    def _run_unrolled_draft(self, h, candidates, prefix, step_batches, draft_depth):
        outs = []
        pre_norm = None
        for s in range(draft_depth):
            tok = self.propose_parallel(h, candidates, prefix, pre_norm=pre_norm)
            outs.append(tok)
            if s + 1 < draft_depth:
                h, pre_norm = self._forward(tok, step_batches[s], h, return_draft_norm=True)
        return torch.stack(outs, dim=1)

    def propose_unrolled_parallel(self, last, candidates, prefix, step_batches, draft_depth, allow_capture=True):
        """Execute all draft proposals and intermediate draft steps on GPU, capturing the full tail in one CUDA Graph."""
        qsa_history = bool(step_batches) and hasattr(self.cache, "index_keys") and any(
            self.cache.reserved[slot] * PAGE > 2048 for slot, _, _, _ in step_batches[0].rows)
        for b in step_batches:
            b.qsa_history = qsa_history
        splits = tuple(b.splits for b in step_batches)
        eligible = (self.graph_mode and not qsa_history and len(last) in (1, 2, 3, 4, 5, 6, 7, 8)
                    and all(splits) and len(set(splits)) == 1)
        if not eligible:
            return self._run_unrolled_draft(last, candidates, prefix, step_batches, draft_depth)
        key = (len(last), splits[0], candidates is not None, draft_depth, prefix)
        if key not in self._draft_tail_warmed:
            self._draft_tail_warmed.add(key)
            return self._run_unrolled_draft(last, candidates, prefix, step_batches, draft_depth)
        if key not in self._draft_tail_graphs:
            if not allow_capture or len(self._draft_tail_graphs) >= 48:
                return self._run_unrolled_draft(last, candidates, prefix, step_batches, draft_depth)
            static_last = last.clone()
            static_cands = None if candidates is None else candidates.clone()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._draft_tail_pool):
                out_props = self._run_unrolled_draft(static_last, static_cands, prefix, step_batches, draft_depth)
            self._draft_tail_graphs[key] = (g, static_last, static_cands, step_batches, out_props)
        g, static_last, static_cands, static_batches, out_props = self._draft_tail_graphs[key]
        static_last.copy_(last)
        if candidates is not None:
            static_cands.copy_(candidates)
        if static_batches and step_batches and static_batches[0] is not step_batches[0]:
            sp = getattr(static_batches[0], "_packed_data", None)
            np_ = getattr(step_batches[0], "_packed_data", None)
            if sp is not None and np_ is not None and sp.shape == np_.shape:
                sp.copy_(np_)
            else:
                for sb, b in zip(static_batches, step_batches):
                    if sb is not b:
                        sb.data.copy_(b.data)
        g.replay()
        return out_props

    def propose_parallel(self, hidden, candidates, prefix, *, pre_norm=None):
        """Vocab-parallel MTP draft scoring across rank 0 and rank 1."""
        mixed = self.draft_mix.mix_pre_normed(*pre_norm)[0] if pre_norm is not None else self.draft_mix.mix(hidden)[0]
        if candidates is None:
            local_val, local_idx = project(mixed, self.head).max(dim=-1)
            local_val = local_val.float()
            global_idx = (local_idx + self.vocab_offset).to(torch.int32)
        elif self.draft_head is not None and prefix == self.draft_head_size:
            estimates = self.draft_head.linear(mixed)
            local_val, global_idx = ops.rerank_draft_candidates_local(
                mixed, self.head, candidates, estimates,
                prefix_weight=self.draft_prefix_head,
                prefix_offset=self.draft_prefix_offset,
                tail_offset=self.vocab_offset,
            )
        else:
            half_p = prefix // 2
            p_w = self.head[:half_p] if self.parallel.rank == 0 else self.draft_prefix_head
            p_scores = project(mixed, p_w)
            p_val, p_idx = p_scores.max(dim=-1)
            p_id = (p_idx + self.draft_prefix_offset).to(torch.int32)
            t_scores = ops._draft_row_scores(mixed, self.head, candidates)
            t_val, t_pos = t_scores.max(dim=-1)
            t_id = candidates.gather(1, t_pos[:, None]).flatten().to(torch.int32) + self.vocab_offset
            p_f, t_f = p_val.float(), t_val.float()
            take_p = (p_f > t_f) | ((p_f == t_f) & (p_id < t_id))
            local_val = torch.where(take_p, p_f, t_f)
            global_idx = torch.where(take_p, p_id, t_id)
        pair = torch.stack((local_val.view(torch.int32), global_idx), dim=-1).contiguous()
        peer_pair = self.parallel.exchange_peer(pair)
        peer_val = peer_pair[:, 0].view(torch.float32)
        peer_idx = peer_pair[:, 1]
        take_local = (local_val > peer_val) | ((local_val == peer_val) & (global_idx < peer_idx))
        return torch.where(take_local, global_idx, peer_idx).long()

    def propose(self, hidden, candidates, prefix):
        mixed = self.draft_mix.mix(hidden)[0]
        if candidates is None:
            return project(mixed, self.head).argmax(-1)
        if self.draft_head is not None and prefix == self.draft_head_size:
            estimates = self.draft_head.linear(mixed)[:, :prefix]
            return ops.rerank_draft_candidates(mixed, self.head, candidates, estimates)
        return ops.score_draft_candidates(mixed, self.head, candidates, project(mixed, self.head[:prefix]))
