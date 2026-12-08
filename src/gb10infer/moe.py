"""Packed routed experts and BF16 shared experts for the GB10 Qwen MoE backends."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import ops


@triton.jit
def _merge_shared(Routed, Shared, Gate, Out):
    row = tl.program_id(0)
    offset = row * 2048 + tl.program_id(1) * 512 + tl.arange(0, 512)
    routed = tl.load(Routed + offset).to(tl.float32)
    shared = tl.load(Shared + offset).to(tl.float32)
    # Preserve both BF16 boundaries of sigmoid(gate) * shared before adding the routed output.
    gain = tl.sigmoid(tl.load(Gate + row).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    gated = (shared * gain).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offset, routed + gated)


def merge_shared(routed, shared, gate):
    output = torch.empty_like(routed)
    _merge_shared[(len(routed), 4)](routed, shared, gate, output, enable_fp_fusion=False)
    return output


@triton.jit
def _sort_expert_tokens(Tokens, Owners, Count, PAIRS: tl.constexpr, BLOCK: tl.constexpr, REGION: tl.constexpr):
    block = tl.program_id(0)
    end = tl.load(Count)
    if block * BLOCK < end:
        expert = tl.load(Owners + block)
        previous = tl.load(Owners + block - 1, block > 0, other=-1)
        if expert != previous:
            # Top-k selects any given expert at most once per token. Only the
            # first block of each expert writes, including that expert's padding.
            i = tl.arange(0, REGION)
            offset = block * BLOCK + i
            owner = tl.load(Owners + block + i // BLOCK, offset < end, other=-1)
            valid = owner == expert
            tokens = tl.load(Tokens + offset, valid, other=PAIRS)
            tl.store(Tokens + offset, tl.sort(tokens, descending=False), valid)


def align_experts(ids, block_size, expert_map=None):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    tokens, owners, count = moe_align_block_size(ids, block_size, 256, expert_map, ignore_invalid_experts=True)
    if len(ids) > 1:
        pairs = ids.numel()
        region = triton.next_power_of_2(triton.cdiv(len(ids), block_size) * block_size)
        if region <= 1024:
            _sort_expert_tokens[(owners.numel(),)](tokens, owners, count, pairs, block_size, region)
        else:
            # Larger custom prefill budgets use a device sort with a unique key
            # per valid assignment. Move the unwritten allocation tail to the end.
            pos = torch.arange(tokens.numel(), device=ids.device)
            stride = pairs + 1
            keys = owners[pos // block_size].long() * stride + tokens
            keys = torch.where(pos < count, keys, 256 * stride + pairs)
            tokens = (keys.sort().values % stride).int()
    return tokens, owners, count


class MarlinExperts:
    """Run packed INT4 experts. With expert_rank 0 or 1, return that rank's FP32 partial sum."""

    def __init__(self, reader, prefix, *, expert_rank=None):
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import _fused_marlin_moe
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
        from vllm.scalar_type import scalar_types

        self.gemm = _fused_marlin_moe
        self.quant_type = scalar_types.uint4b8
        self.expert_ids = range(256)
        self.expert_map = None
        if expert_rank is not None:
            if type(expert_rank) is not int or expert_rank not in (0, 1):
                raise ValueError("two expert ranks required")
            first = 128 * expert_rank
            self.expert_ids = range(first, first + 128)
            self.expert_map = torch.full((256,), -1, dtype=torch.int32, device=reader.device)
            self.expert_map[first:first + 128] = torch.arange(128, dtype=torch.int32, device=reader.device)
        self.workspace = marlin_make_workspace_new(reader.device, 4)
        self.gate_up, self.gate_up_scales = self._pack(reader, prefix, ("gate_proj", "up_proj"), 2048, 512)
        self.down, self.down_scales = self._pack(reader, prefix, ("down_proj",), 512, 2048)

    def _pack(self, reader, prefix, projections, k, output_width):
        from vllm import _custom_ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales

        n = output_width * len(projections)
        groups = torch.arange(k, dtype=torch.int32) // self.group_size
        experts = len(self.expert_ids)
        packed = torch.empty((experts, k // 16, n * 2), device=reader.device, dtype=torch.int32)
        scales = torch.empty((experts, k // self.group_size, n), device=reader.device, dtype=torch.bfloat16)
        # Repack a few experts at a time to bound temporary CPU and device allocations.
        per_batch = 16
        perm = torch.empty((per_batch, 0), device=reader.device, dtype=torch.int32)
        for first in range(0, experts, per_batch):
            weights, factors = [], []
            for expert in self.expert_ids[first:first + per_batch]:
                paths = [f"{prefix}experts.{expert}.{name}." for name in projections]
                q, s = [], []
                for path in paths:
                    w, scale = self._read_projection(reader, path, k, output_width, groups)
                    q.append(w)
                    s.append(scale)
                weights.append(torch.cat(q, dim=1) if len(q) > 1 else q[0])
                factors.append(torch.cat(s, dim=1) if len(s) > 1 else s[0])
            q_batch = torch.stack(weights).to(reader.device)
            s_batch = torch.stack(factors).to(reader.device, dtype=torch.bfloat16)
            packed[first:first + per_batch] = _custom_ops.gptq_marlin_moe_repack(q_batch, perm, k, n, 4)
            scales[first:first + per_batch] = marlin_permute_scales(s_batch, k, n, self.group_size).view_as(s_batch)
        return packed, scales

    def __call__(self, x, probabilities, ids):
        # Match Marlin's M-tile choice, but place each expert's rows in a stable
        # order. Changing tile membership can change the BF16 split-K result.
        top_k = ids.shape[1]
        block = next((b for b in (8, 16, 32, 48) if ids.numel() < .9 * 256 * b), 64)
        tokens, owners, count = align_experts(ids, block, self.expert_map)
        result = self.gemm(x, self.gate_up, self.down, None, None, self.gate_up_scales, self.down_scales,
                           probabilities, top_k, self.quant_type, False, self.expert_map, block, tokens, owners, count,
                           workspace=self.workspace)
        # Marlin zeroes unassigned rows for a shard. Round only after adding both ranks' partial sums.
        dtype = x.dtype if self.expert_map is None else torch.float32
        return result.view(len(x), top_k, x.shape[1]).sum(dim=1, dtype=dtype)


class GPTQExperts(MarlinExperts):
    group_size = 128

    @staticmethod
    def _read_projection(reader, path, k, n, groups):
        w = reader.tensor(path + "qweight")
        scales = reader.tensor(path + "scales")
        zeros = reader.tensor(path + "qzeros")
        if (w.shape != (k // 8, n) or w.dtype != torch.int32 or scales.shape != (k // 128, n)
                or zeros.shape != (k // 128, n // 8) or not torch.all(zeros == 0x88888888 - (1 << 32))
                or not torch.equal(reader.tensor(path + "g_idx"), groups)):
            raise ValueError(f"unsupported GPTQ layout, zero-point or group order at {path}")
        return w, scales


class CompressedInt4Experts(MarlinExperts):
    """Symmetric compressed-tensors stores the same unsigned nibbles, output-major."""

    group_size = 32

    @staticmethod
    def _read_projection(reader, path, k, n, groups):
        w = reader.tensor(path + "weight_packed")
        scales = reader.tensor(path + "weight_scale")
        if (w.shape != (n, k // 8) or w.dtype != torch.int32 or scales.shape != (n, k // 32)
                or scales.dtype != torch.bfloat16 or reader.tensor(path + "weight_shape").tolist() != [n, k]):
            raise ValueError(f"unsupported group-32 compressed-tensors expert at {path}")
        return w.T, scales.T


class TPInt4Experts(CompressedInt4Experts):
    """TP=2 across all 256 group-32 INT4 experts (intermediate 512 -> 256 per rank, zero load imbalance)."""

    def __init__(self, reader, prefix, *, tp_rank, fast_align=None):
        from vllm import _custom_ops
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import _fused_marlin_moe
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new, marlin_permute_scales,
        )
        from vllm.scalar_type import scalar_types

        if type(tp_rank) is not int or tp_rank not in (0, 1):
            raise ValueError("two TP ranks required")
        self.gemm = _fused_marlin_moe
        self.quant_type = scalar_types.uint4b8
        self.expert_ids = range(256)
        self.expert_map = None
        self.tp_rank = tp_rank
        self.fast_align = fast_align
        self.workspace = marlin_make_workspace_new(reader.device, 4)
        col_slice = slice(256 * tp_rank, 256 * (tp_rank + 1))
        self.gate_up, self.gate_up_scales = self._pack_tp_gu(reader, prefix, col_slice, _custom_ops, marlin_permute_scales)
        self.down, self.down_scales = self._pack_tp_down(reader, prefix, col_slice, _custom_ops, marlin_permute_scales)

    def _pack_tp_gu(self, reader, prefix, out_slice, _custom_ops, marlin_permute_scales):
        k, out_w = 2048, 256
        n = out_w * 2
        packed = torch.empty((256, k // 16, n * 2), device=reader.device, dtype=torch.int32)
        scales = torch.empty((256, k // 32, n), device=reader.device, dtype=torch.bfloat16)
        per_batch = 16
        perm = torch.empty((per_batch, 0), device=reader.device, dtype=torch.int32)
        for first in range(0, 256, per_batch):
            ws, ss = [], []
            for e in range(first, first + per_batch):
                qs, scs = [], []
                for name in ("gate_proj", "up_proj"):
                    path = f"{prefix}experts.{e}.{name}."
                    w = reader.tensor(path + "weight_packed")
                    s = reader.tensor(path + "weight_scale")
                    if (w.shape != (512, k // 8) or w.dtype != torch.int32 or s.shape != (512, k // 32)
                            or s.dtype != torch.bfloat16):
                        raise ValueError(f"unsupported group-32 compressed-tensors expert at {path}")
                    qs.append(w[out_slice].T)
                    scs.append(s[out_slice].T)
                ws.append(torch.cat(qs, dim=1))
                ss.append(torch.cat(scs, dim=1))
            qb = torch.stack(ws).to(reader.device)
            sb = torch.stack(ss).to(reader.device, dtype=torch.bfloat16)
            packed[first:first + per_batch] = _custom_ops.gptq_marlin_moe_repack(qb, perm, k, n, 4)
            scales[first:first + per_batch] = marlin_permute_scales(sb, k, n, 32).view_as(sb)
        return packed, scales

    def _pack_tp_down(self, reader, prefix, in_slice, _custom_ops, marlin_permute_scales):
        k, n = 256, 2048
        k_pack_slice = slice(in_slice.start // 8, in_slice.stop // 8)
        k_scale_slice = slice(in_slice.start // 32, in_slice.stop // 32)
        packed = torch.empty((256, k // 16, n * 2), device=reader.device, dtype=torch.int32)
        scales = torch.empty((256, k // 32, n), device=reader.device, dtype=torch.bfloat16)
        per_batch = 16
        perm = torch.empty((per_batch, 0), device=reader.device, dtype=torch.int32)
        for first in range(0, 256, per_batch):
            ws, ss = [], []
            for e in range(first, first + per_batch):
                path = f"{prefix}experts.{e}.down_proj."
                w = reader.tensor(path + "weight_packed")
                s = reader.tensor(path + "weight_scale")
                if (w.shape != (2048, 512 // 8) or w.dtype != torch.int32 or s.shape != (2048, 512 // 32)
                        or s.dtype != torch.bfloat16):
                    raise ValueError(f"unsupported group-32 compressed-tensors expert at {path}")
                ws.append(w[:, k_pack_slice].T)
                ss.append(s[:, k_scale_slice].T)
            qb = torch.stack(ws).to(reader.device)
            sb = torch.stack(ss).to(reader.device, dtype=torch.bfloat16)
            packed[first:first + per_batch] = _custom_ops.gptq_marlin_moe_repack(qb, perm, k, n, 4)
            scales[first:first + per_batch] = marlin_permute_scales(sb, k, n, 32).view_as(sb)
        return packed, scales

    def forward_topk_raw(self, x, probabilities, ids):
        top_k = ids.shape[1]
        block = next((b for b in (8, 16, 32, 48) if ids.numel() < .9 * 256 * b), 64)
        if self.fast_align is not None and ids.numel() <= 64:
            tokens, owners, count = self.fast_align(ids, block)
        else:
            tokens, owners, count = align_experts(ids, block, None)
        return self.gemm(x, self.gate_up, self.down, None, None, self.gate_up_scales, self.down_scales,
                         probabilities, top_k, self.quant_type, False, None, block, tokens, owners, count,
                         workspace=self.workspace)

    def __call__(self, x, probabilities, ids):
        result = self.forward_topk_raw(x, probabilities, ids)
        return result.view(len(x), ids.shape[1], x.shape[1]).sum(dim=1, dtype=torch.float32)


class BF16Experts:
    """Qwen ships the single MTP layer's routed experts in BF16."""

    def __init__(self, reader, prefix):
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        self.gemm = fused_experts
        self.gate_up = torch.empty((256, 1024, 2048), device=reader.device, dtype=torch.bfloat16)
        self.down = torch.empty((256, 2048, 512), device=reader.device, dtype=torch.bfloat16)
        for i in range(256):
            path = f"{prefix}experts.{i}."
            self.gate_up[i, :512].copy_(reader.tensor(path + "gate_proj.weight"))
            self.gate_up[i, 512:].copy_(reader.tensor(path + "up_proj.weight"))
            self.down[i].copy_(reader.tensor(path + "down_proj.weight"))

    def __call__(self, x, probabilities, ids):
        return self.gemm(x, self.gate_up, self.down, probabilities, ids)


class SparseMoE:
    def __init__(self, reader, prefix, *, draft=False, expert_type=None, tp_rank=None, fused_router=None,
                 fused_router_sgate=None, side_stream=None):
        self.router = reader.get(prefix + "gate.weight")
        self.shared_gate = reader.get(prefix + "shared_expert_gate.weight")
        self.fused_router = fused_router
        self.fused_router_sgate = fused_router_sgate
        self.side_stream = side_stream
        self.router_sgate = None
        if fused_router_sgate is not None:
            # Pack [256 router rows; 1 shared_gate row; 7 zero pad rows] -> [264, 2048] (16-byte aligned).
            rs = torch.zeros((264, self.router.shape[1]), dtype=self.router.dtype, device=self.router.device)
            rs[:256].copy_(self.router)
            rs[256:257].copy_(self.shared_gate)
            self.router_sgate = rs
        shared = prefix + "shared_expert."
        if tp_rank is None:
            self.shared_gate_up = reader.packed([shared + name for name in ("gate_proj.weight", "up_proj.weight")])
            self.shared_down = reader.get(shared + "down_proj.weight")
        else:
            half = slice(256 * tp_rank, 256 * (tp_rank + 1))
            self.shared_gate_up = torch.cat((
                reader.tensor(shared + "gate_proj.weight")[half],
                reader.tensor(shared + "up_proj.weight")[half],
            ), dim=0).to(reader.device)
            self.shared_down = reader.tensor(shared + "down_proj.weight")[:, half].contiguous().to(reader.device)
        if expert_type is None:
            expert_type = BF16Experts if draft else GPTQExperts
        self.experts = expert_type(reader, prefix)

    def _run_shared(self, x):
        if isinstance(self.shared_gate_up, torch.Tensor):
            s_mid = ops.swiglu(F.linear(x, self.shared_gate_up))
        else:
            s_mid = ops.swiglu(self.shared_gate_up.linear(x))
        return F.linear(s_mid, self.shared_down) if isinstance(self.shared_down, torch.Tensor) else self.shared_down.linear(s_mid)

    def _route(self, x):
        router_sgate = getattr(self, "router_sgate", None)
        if router_sgate is not None:
            logits = F.linear(x, router_sgate)
            return self.fused_router_sgate(logits.contiguous())
        logits = F.linear(x, self.router)
        if self.fused_router is not None:
            probabilities, ids = self.fused_router(logits.contiguous())
        else:
            scores, ids = logits.float().softmax(dim=-1).topk(8, dim=-1)
            probabilities = (scores / scores.sum(dim=-1, keepdim=True)).to(x.dtype).float()
            ids = ids.int()
        gate = F.linear(x, self.shared_gate)
        return probabilities, ids, gate

    def forward_local(self, x):
        probabilities, ids, gate = self._route(x)
        side = getattr(self, "side_stream", None)
        if side is not None and len(x) >= 16:
            main = torch.cuda.current_stream(x.device)
            ev0 = torch.cuda.Event()
            ev0.record(main)
            with torch.cuda.stream(side):
                side.wait_event(ev0)
                shared = self._run_shared(x)
                ev1 = torch.cuda.Event()
                ev1.record(side)
            routed = self.experts(x, probabilities, ids)
            main.wait_event(ev1)
            return routed, shared, gate
        routed = self.experts(x, probabilities, ids)
        shared = self._run_shared(x)
        return routed, shared, gate

    def forward_local_raw(self, x):
        probabilities, ids, gate = self._route(x)
        side = getattr(self, "side_stream", None)
        if side is not None and len(x) >= 16:
            main = torch.cuda.current_stream(x.device)
            ev0 = torch.cuda.Event()
            ev0.record(main)
            with torch.cuda.stream(side):
                side.wait_event(ev0)
                shared = self._run_shared(x)
                ev1 = torch.cuda.Event()
                ev1.record(side)
            routed_raw = self.experts.forward_topk_raw(x, probabilities, ids)
            main.wait_event(ev1)
            return routed_raw, shared, gate
        routed_raw = self.experts.forward_topk_raw(x, probabilities, ids)
        shared = self._run_shared(x)
        return routed_raw, shared, gate

    def __call__(self, x):
        routed, shared, gate = self.forward_local(x)
        return merge_shared(routed, shared, gate)
