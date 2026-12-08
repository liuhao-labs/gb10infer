"""Single-GB10 execution and shared attention projections for Qwen text models."""

from contextlib import ExitStack
from pathlib import Path
import json

import torch
import torch.nn.functional as F
from flashinfer.norm import gemma_rmsnorm
from safetensors import safe_open

from . import ops
from .nvfp4 import NVFP4A16Weight


def attention_layout(c):
    if c["model_type"] == "qwen4_moe_text":
        # Qwen4 exporters use both names for the same QSA layers.
        return ["full_attention" if kind == "indexed_attention" else kind for kind in c["layer_types"]]
    return c["layer_types"]


def validate_checkpoint(config):
    c = config["text_config"]
    expected = {"num_attention_heads": 16, "head_dim": 256, "linear_num_key_heads": 16,
                "linear_num_value_heads": 32, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6, "vocab_size": 248320}
    if c["model_type"] != "qwen4_moe_text":
        expected["attn_output_gate"] = True
    if c["model_type"] in ("qwen3_5_moe_text", "qwen4_moe_text"):
        expected.update(hidden_size=2048, num_hidden_layers=40, num_key_value_heads=2, num_experts=256,
                        num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512)
        quant = config.get("quantization_config", {})
        if c["model_type"] == "qwen4_moe_text":
            from .qwen4 import checkpoint_id
            name = checkpoint_id(config)
            expected.update(hc_count=4, hc_lowrank=256, output_gate_type="sigmoid", ngram_size=3,
                            heads_per_ngram=8, ple_layer_ids=[2], ple_conv_kernel_size=4, ple_embed_dim=2048,
                            indexer_budget=2048, indexer_compress_ratio=4, indexer_head_dim=128,
                            indexer_kv_heads=1, indexer_n_heads=4, split_ngram_parts=128)
        else:
            if any(quant.get(k) != v for k, v in {"quant_method": "gptq", "bits": 4, "group_size": 128,
                                                   "sym": True, "desc_act": False}.items()):
                raise ValueError("35B-A3B requires the official symmetric GPTQ-Int4 group-128 checkpoint")
            name = "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4"
    else:
        expected.update(model_type="qwen3_5_text", hidden_size=4096, intermediate_size=12288,
                        num_hidden_layers=32, num_key_value_heads=4)
        name = "Qwen/Qwen3.5-9B"
    layout = (["linear_attention"] * 3 + ["full_attention"]) * (expected["num_hidden_layers"] // 4)
    if any(c.get(k) != v for k, v in expected.items()) or attention_layout(c) != layout:
        raise ValueError(f"unsupported text geometry for {name}")
    return name


class FP8Weight:
    """E4M3 weight rows and their FP32 dequantization multipliers."""

    def __init__(self, bf16):
        self.data, self.scale = ops.row_fp8(bf16)

    def linear(self, x):
        return self.scaled_mm(*ops.row_fp8(x))

    def scaled_mm(self, q, scale):
        return torch._scaled_mm(q, self.data.T, scale, self.scale.T, out_dtype=torch.bfloat16,
                                use_fast_accum=False)


def project(x, weight):
    if not isinstance(weight, torch.Tensor):
        return weight.linear(x)
    # Keep single-token decode on the GEMM path used by multi-token verification.
    # GB10's single-row GEMV changes BF16 rounding enough to flip some greedy ties.
    if len(x) == 1:
        return F.linear(x.expand(2, -1), weight)[:1]
    return F.linear(x, weight)


class Weights:
    def __init__(self, path, device, stack):
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.path, self.index, self.device = path, index, device
        self.shards = {f: stack.enter_context(safe_open(str(path / f), framework="pt"))
                       for f in set(index.values())}

    def tensor(self, key):
        return self.shards[self.index[key]].get_tensor(key)

    def get(self, key):
        return self.tensor(key).to(self.device)

    def packed(self, keys):
        weights = [self.tensor(k) for k in keys]
        result = torch.empty((sum(w.shape[0] for w in weights), weights[0].shape[1]),
                             dtype=torch.bfloat16, device=self.device)
        offset = 0
        for w in weights:
            if w.dtype != result.dtype:
                raise ValueError("expected BF16 projection weights")
            result[offset:offset + len(w)].copy_(w)
            offset += len(w)
        return result


class AttentionLayer:
    def __init__(self, reader, prefix, kind, index, *, tp_rank=None):
        self.kind, self.index = kind, index
        get = lambda suffix: reader.get(prefix + suffix)
        pack = lambda *names: reader.packed([prefix + name + ".weight" for name in names])
        if kind == "linear_attention":
            if tp_rank is None:
                self.proj = pack("linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
                                 "linear_attn.in_proj_b", "linear_attn.in_proj_a")
                self.conv = get("linear_attn.conv1d.weight").view(8192, 4)
                self.decay = -get("linear_attn.A_log").float().exp()
                self.bias = get("linear_attn.dt_bias")
                self.gate_norm = get("linear_attn.norm.weight")
                self.out = get("linear_attn.out_proj.weight")
            else:
                qkv = reader.tensor(prefix + "linear_attn.in_proj_qkv.weight")
                z = reader.tensor(prefix + "linear_attn.in_proj_z.weight")
                b = reader.tensor(prefix + "linear_attn.in_proj_b.weight")
                a = reader.tensor(prefix + "linear_attn.in_proj_a.weight")
                qs = slice(1024 * tp_rank, 1024 * (tp_rank + 1))
                ks = slice(2048 + 1024 * tp_rank, 2048 + 1024 * (tp_rank + 1))
                vs = slice(4096 + 2048 * tp_rank, 4096 + 2048 * (tp_rank + 1))
                zs = slice(2048 * tp_rank, 2048 * (tp_rank + 1))
                hs = slice(16 * tp_rank, 16 * (tp_rank + 1))
                self.proj = torch.cat((qkv[qs], qkv[ks], qkv[vs], z[zs], b[hs], a[hs]), dim=0).to(reader.device)
                conv = reader.tensor(prefix + "linear_attn.conv1d.weight").view(8192, 4)
                self.conv = torch.cat((conv[qs], conv[ks], conv[vs]), dim=0).contiguous().to(reader.device)
                self.decay = -reader.tensor(prefix + "linear_attn.A_log")[hs].to(reader.device).float().exp()
                self.bias = reader.tensor(prefix + "linear_attn.dt_bias")[hs].contiguous().to(reader.device)
                self.gate_norm = get("linear_attn.norm.weight")
                self.out = reader.tensor(prefix + "linear_attn.out_proj.weight")[:, zs].contiguous().to(reader.device)
        else:
            if tp_rank is None:
                self.proj = pack("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
                self.q_norm, self.k_norm = get("self_attn.q_norm.weight"), get("self_attn.k_norm.weight")
                self.out = get("self_attn.o_proj.weight")
            else:
                q = reader.tensor(prefix + "self_attn.q_proj.weight")[4096 * tp_rank:4096 * (tp_rank + 1)]
                k = reader.tensor(prefix + "self_attn.k_proj.weight")[256 * tp_rank:256 * (tp_rank + 1)]
                v = reader.tensor(prefix + "self_attn.v_proj.weight")[256 * tp_rank:256 * (tp_rank + 1)]
                self.proj = torch.cat((q, k, v), dim=0).to(reader.device)
                self.q_norm, self.k_norm = get("self_attn.q_norm.weight"), get("self_attn.k_norm.weight")
                out_cols = slice(2048 * tp_rank, 2048 * (tp_rank + 1))
                self.out = reader.tensor(prefix + "self_attn.o_proj.weight")[:, out_cols].contiguous().to(reader.device)


class Layer(AttentionLayer):
    def __init__(self, reader, prefix, kind, index, *, moe=False, draft=False):
        super().__init__(reader, prefix, kind, index)
        self.pre = reader.get(prefix + "input_layernorm.weight")
        self.post = reader.get(prefix + "post_attention_layernorm.weight")
        self.moe = None
        if moe:
            from .moe import SparseMoE
            self.moe = SparseMoE(reader, prefix + "mlp.", draft=draft)
        else:
            self.gate_up = reader.packed([prefix + "mlp." + proj + ".weight" for proj in ("gate_proj", "up_proj")])
            self.down = reader.get(prefix + "mlp.down_proj.weight")


class ModelRunner:
    def __init__(self, path, max_len, depth, cache, graphs, extension, fp8="off", draft_prefix=0,
                 mtp_w4a16=False, gdn_input_w4a16=False, config=None):
        if config is None:
            config = json.loads((path / "config.json").read_bytes())
            validate_checkpoint(config)
        c = config["text_config"]
        moe = c["model_type"] == "qwen3_5_moe_text"
        rope = c["rope_parameters"]
        if rope["rope_type"] != "default" or rope["partial_rotary_factor"] != 0.25:
            raise ValueError("unsupported rotary embedding configuration")
        if max_len > c["max_position_embeddings"] or (depth and c["mtp_num_hidden_layers"] != 1):
            raise ValueError("unsupported context length or MTP checkpoint")
        self.cache, self.graph_mode = cache, graphs
        self.graphs, self.warmed = {}, set()
        self._target_pool = torch.cuda.graph_pool_handle() if graphs else None
        self._draft_pool = torch.cuda.graph_pool_handle() if graphs else None
        # The compiled residual/MTP normalization extension specializes on 4096 columns.
        self.extension = extension is not None and c["hidden_size"] == 4096
        if self.extension:
            torch.ops.load_library(str(Path(extension).resolve()))
        inv = 1. / (rope["rope_theta"] ** (torch.arange(0, 64, 2, device=cache.device).float() / 64))
        angles = torch.arange(max_len, device=cache.device).float()[:, None] * inv[None, :]
        self.cos, self.sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        eos = c["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])
        generation = path / "generation_config.json"
        if generation.is_file():
            extra = json.loads(generation.read_text()).get("eos_token_id", [])
            self.eos.update(extra if isinstance(extra, list) else [extra])
        # This checkpoint also uses the tokenizer's end-of-message token for chat.
        tokenizer_config = path / "tokenizer_config.json"
        if tokenizer_config.is_file():
            tokens = json.loads(tokenizer_config.read_text())
            end = tokens.get("eos_token")
            if isinstance(end, dict):
                end = end.get("content")
            if end:
                self.eos.update(int(i) for i, token in tokens.get("added_tokens_decoder", {}).items()
                                if token.get("content") == end)
        self.vocab_size = c["vocab_size"]
        draft_pack = FP8Weight if fp8 != "off" else None
        if mtp_w4a16:
            draft_pack = NVFP4A16Weight
        with ExitStack() as stack:
            w = Weights(path, cache.device, stack)
            prefix = "model.language_model."
            self.embed = w.get(prefix + "embed_tokens.weight")
            self.head = w.get("lm_head.weight")
            self.draft_head = None
            self.draft_head_size = draft_prefix
            if depth and draft_pack and draft_prefix and (mtp_w4a16 or draft_prefix % 16 == 0):
                # The verifier and sparse draft tail share the original BF16 weights.
                self.draft_head = draft_pack(self.head[:draft_prefix])
            self.norm = w.get(prefix + "norm.weight")
            self.layers = []
            counts = {"linear_attention": 0, "full_attention": 0}
            for i, kind in enumerate(c["layer_types"]):
                layer = Layer(w, f"{prefix}layers.{i}.", kind, counts[kind], moe=moe)
                if fp8 == "linear":
                    self.pack_projections(layer, FP8Weight)
                elif gdn_input_w4a16 and kind == "linear_attention":
                    layer.proj = NVFP4A16Weight(layer.proj)
                self.layers.append(layer)
                counts[kind] += 1
            if depth:
                self.draft_layers = [Layer(w, "mtp.layers.0.", "full_attention", counts["full_attention"],
                                           moe=moe, draft=True)]
                self.draft_norm = w.get("mtp.norm.weight")
                self.draft_embed_norm = w.get("mtp.pre_fc_norm_embedding.weight")
                self.draft_hidden_norm = w.get("mtp.pre_fc_norm_hidden.weight")
                self.fc = w.get("mtp.fc.weight")
                if draft_pack:
                    self.pack_projections(self.draft_layers[0], draft_pack)
                    self.fc = draft_pack(self.fc)

    @staticmethod
    def pack_projections(layer, pack):
        for name in ("proj", "out", "gate_up", "down"):
            setattr(layer, name, pack(getattr(layer, name)))

    def residual_norm(self, x, residual, weight):
        if self.extension:
            return torch.ops.gb10infer.residual_rmsnorm(x, residual, weight)
        if x.shape[1] == 2048:
            return ops.residual_norm_2048(x, residual, weight)
        summed = x.float() + residual.float()
        normed = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)
        return (normed * (1 + weight.float())).bfloat16(), summed.bfloat16()

    def _forward(self, ids, batch, previous):
        x = F.embedding(ids, self.embed)
        layers, final = self.layers, self.norm
        if previous is not None:
            if self.extension:
                x = torch.ops.gb10infer.mtp_norm_concat(x, previous, self.draft_embed_norm, self.draft_hidden_norm)
            else:
                x = torch.cat((gemma_rmsnorm(x, self.draft_embed_norm), gemma_rmsnorm(previous, self.draft_hidden_norm)), -1)
            x = project(x, self.fc)
            layers, final = self.draft_layers, self.draft_norm
        residual = None
        for layer in layers:
            if residual is None:
                residual = x
                x = gemma_rmsnorm(x, layer.pre, 1e-6)
            else:
                x, residual = self.residual_norm(x, residual, layer.pre)
            proj = project(x, layer.proj)
            if layer.kind == "linear_attention":
                core = ops.gdn(proj, layer.conv, layer.decay, layer.bias, layer.gate_norm,
                               self.cache, layer.index, batch)
            else:
                core = ops.attention(proj, layer.q_norm, layer.k_norm, self.cos, self.sin,
                                     self.cache, layer.index, batch)
            x, residual = self.residual_norm(project(core, layer.out), residual, layer.post)
            if layer.moe is not None:
                x = layer.moe(x)
                continue
            gate_up = project(x, layer.gate_up)
            if isinstance(layer.down, FP8Weight) and 16 <= len(gate_up) <= 512:
                x = layer.down.scaled_mm(*ops.swiglu_fp8(gate_up))
            else:
                x = project(ops.swiglu(gate_up), layer.down)
        return self.residual_norm(x, residual, final)[0]

    def can_capture(self):
        limit = 128 if getattr(self.cache, "expert_parallel", None) is not None else 24
        return len(self.graphs) < limit

    def forward(self, ids, batch, previous=None):
        # All graph-visible lengths, physical pages and state slots are device data.
        # First use executes eagerly to compile Triton and initialize library kernels.
        graph_len = max(5, self.cache.single_verify) if batch.size == 1 else 5
        has_ep = getattr(self.cache, "expert_parallel", None) is not None
        allowed_sizes = (1, 2, 3, 4, 5, 6, 7, 8, 16, 32) if has_ep else (1, 2, 4, 8, 16, 32)
        # Single full-attention draft layer (Qwen4 MTP) does not use batch.offsets/uniform, so pad ragged
        # draft_init into fixed power/step buckets using the permanent scratch KV page -> zero mid-wave captures.
        if (previous is not None
                and has_ep
                and self.graph_mode
                and batch.splits
                and not batch.has_trials
                and 0 < len(ids) <= 40
                and hasattr(self.cache, "scratch_addr")
                and len(getattr(self, "draft_layers", ())) == 1
                and self.draft_layers[0].kind == "full_attention"):
            n = len(ids)
            pad_n = next(b for b in (1, 2, 3, 4, 5, 8, 16, 24, 32, 40) if n <= b)
            key = ("draft_pad", pad_n, batch.splits)
            if key not in self.warmed or key not in self.graphs:
                if key in self.warmed and (not self.can_capture() or not getattr(batch, "allow_capture", True)):
                    return self._forward(ids, batch, previous)
                static_ids = torch.zeros((pad_n,), dtype=ids.dtype, device=ids.device)
                static_prev = torch.zeros((pad_n, previous.shape[1]), dtype=previous.dtype, device=previous.device)
                static_pos = torch.zeros((pad_n,), dtype=torch.int32, device=ids.device)
                static_addr = torch.full((pad_n,), self.cache.scratch_addr, dtype=torch.int32, device=ids.device)
                static_tslots = torch.zeros((pad_n,), dtype=torch.int32, device=ids.device)
                static_ids[:n].copy_(ids)
                static_prev[:n].copy_(previous)
                static_pos[:n].copy_(batch.positions)
                static_addr[:n].copy_(batch.addresses)
                static_tslots[:n].copy_(batch.token_slots)
                pad_batch = type(batch).__new__(type(batch))
                pad_batch.rows = batch.rows
                pad_batch.size = batch.size
                pad_batch.one = False
                pad_batch.has_trials = False
                pad_batch.splits = batch.splits
                pad_batch.uniform = 0
                pad_batch.qsa_history = False
                pad_batch.positions = static_pos
                pad_batch.addresses = static_addr
                pad_batch.token_slots = static_tslots
                pad_batch.offsets = batch.offsets
                pad_batch.slots = batch.slots
                pad_batch.trials = batch.trials
                pad_batch.data = None
                if key not in self.warmed:
                    self.warmed.add(key)
                    return self._forward(static_ids, pad_batch, static_prev)[:n]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._draft_pool):
                    out = self._forward(static_ids, pad_batch, static_prev)
                self.graphs[key] = (graph, static_ids, static_prev, static_pos, static_addr, static_tslots, out)
                graph.replay()
                return out[:n]
            graph, static_ids, static_prev, static_pos, static_addr, static_tslots, out = self.graphs[key]
            static_ids[:n].copy_(ids)
            static_prev[:n].copy_(previous)
            static_pos[:n].copy_(batch.positions)
            static_addr[:n].copy_(batch.addresses)
            static_tslots[:n].copy_(batch.token_slots)
            if n < pad_n:
                static_ids[n:].zero_()
                static_prev[n:].zero_()
                static_pos[n:].zero_()
                static_addr[n:].fill_(self.cache.scratch_addr)
                static_tslots[n:].zero_()
            graph.replay()
            return out[:n]
        eligible = (self.graph_mode and batch.splits and 0 < batch.uniform <= graph_len
                    and batch.size in allowed_sizes and len(ids) <= 64)
        key = (previous is not None, batch.size, batch.uniform, batch.has_trials, batch.splits)
        if not eligible or (key not in self.warmed):
            if eligible:
                self.warmed.add(key)
            return self._forward(ids, batch, previous)
        if key not in self.graphs:
            if not self.can_capture() or not getattr(batch, "allow_capture", True):
                return self._forward(ids, batch, previous)
            static_ids = ids.clone()
            static_prev = None if previous is None else previous.clone()
            graph = torch.cuda.CUDAGraph()
            pool = self._target_pool if previous is None else self._draft_pool
            with torch.cuda.graph(graph, pool=pool):
                out = self._forward(static_ids, batch, static_prev)
            self.graphs[key] = (graph, static_ids, batch, static_prev, out)
        graph, static_ids, static_batch, static_prev, out = self.graphs[key]
        if static_batch is not batch:
            static_batch.data.copy_(batch.data)
        static_ids.copy_(ids)
        if previous is not None:
            static_prev.copy_(previous)
        graph.replay()
        return out

    def logits(self, hidden):
        return project(hidden, self.head)

    def propose(self, hidden, candidates, prefix):
        if candidates is None:
            return self.logits(hidden).argmax(-1)
        head = self.draft_head
        if head is None or self.draft_head_size != prefix:
            head = self.head[:prefix]
        prefix_logits = project(hidden, head)
        return ops.score_draft_candidates(hidden, self.head, candidates, prefix_logits)
