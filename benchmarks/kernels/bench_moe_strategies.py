"""Microbenchmark Qwen4 MoE sharding (EP contiguous, EP interleaved, TP=2), Shared Expert, and HC on node0+node1."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.nn.functional as F

from gb10infer import ops
from gb10infer.model import Weights, project
from gb10infer.moe import CompressedInt4Experts, align_experts, merge_shared
from gb10infer.qwen4_ops import HyperConnection


def load_rdma(so_path):
    spec = importlib.util.spec_from_file_location("gb10_rdma", str(so_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class InterleavedInt4Experts(CompressedInt4Experts):
    """Shard experts by parity (even on rank 0, odd on rank 1) to reduce contiguous load skew."""

    def __init__(self, reader, prefix, expert_rank):
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import _fused_marlin_moe
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
        from vllm.scalar_type import scalar_types

        self.gemm = _fused_marlin_moe
        self.quant_type = scalar_types.uint4b8
        self.expert_ids = list(range(expert_rank, 256, 2))
        self.expert_map = torch.full((256,), -1, dtype=torch.int32, device=reader.device)
        for local_i, global_e in enumerate(self.expert_ids):
            self.expert_map[global_e] = local_i
        self.workspace = marlin_make_workspace_new(reader.device, 4)
        self.gate_up, self.gate_up_scales = self._pack(reader, prefix, ("gate_proj", "up_proj"), 2048, 512)
        self.down, self.down_scales = self._pack(reader, prefix, ("down_proj",), 512, 2048)


class TPInt4Experts(CompressedInt4Experts):
    """TP=2 across all 256 experts: intermediate 512 -> 256 per rank (perfect 50/50 load balance!)."""

    def __init__(self, reader, prefix, tp_rank):
        from vllm import _custom_ops
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import _fused_marlin_moe
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (
            marlin_make_workspace_new, marlin_permute_scales,
        )
        from vllm.scalar_type import scalar_types

        self.gemm = _fused_marlin_moe
        self.quant_type = scalar_types.uint4b8
        self.expert_ids = range(256)
        self.expert_map = None
        self.tp_rank = tp_rank
        self.workspace = marlin_make_workspace_new(reader.device, 4)

        # gate_proj, up_proj: original (512, 2048) -> slice output rows [256*r : 256*(r+1)]
        # down_proj: original (2048, 512) -> slice input cols [256*r : 256*(r+1)]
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
                    w = reader.tensor(path + "weight_packed")[out_slice].T  # (k//8, 256)
                    s = reader.tensor(path + "weight_scale")[out_slice].T   # (k//32, 256)
                    qs.append(w); scs.append(s)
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
                w = reader.tensor(path + "weight_packed")[:, k_pack_slice].T  # (256//8, 2048)
                s = reader.tensor(path + "weight_scale")[:, k_scale_slice].T  # (256//32, 2048)
                ws.append(w); ss.append(s)
            qb = torch.stack(ws).to(reader.device)
            sb = torch.stack(ss).to(reader.device, dtype=torch.bfloat16)
            packed[first:first + per_batch] = _custom_ops.gptq_marlin_moe_repack(qb, perm, k, n, 4)
            scales[first:first + per_batch] = marlin_permute_scales(sb, k, n, 32).view_as(sb)
        return packed, scales

    def __call__(self, x, probabilities, ids):
        top_k = ids.shape[1]
        block = next((b for b in (8, 16, 32, 48) if ids.numel() < .9 * 256 * b), 64)
        tokens, owners, count = align_experts(ids, block, None)
        result = self.gemm(x, self.gate_up, self.down, None, None, self.gate_up_scales, self.down_scales,
                           probabilities, top_k, self.quant_type, False, None, block, tokens, owners, count,
                           workspace=self.workspace)
        return result.view(len(x), top_k, x.shape[1]).sum(dim=1, dtype=torch.float32)


def capture_and_time(fn, scrub, samples=32, barrier_fn=None):
    for _ in range(3):
        out = fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(samples):
        scrub.zero_()
        torch.cuda.synchronize()
        if barrier_fn:
            barrier_fn()
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        times.append(1000.0 * s.elapsed_time(e))
    return out, median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--rdma-so", type=Path, required=True)
    p.add_argument("--hcas", required=True)
    args = p.parse_args()

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    rendezvous = dist.rendezvous("env://", timeout=timedelta(seconds=60))
    store, rank, world = next(rendezvous)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=world, device_id=device,
                            timeout=timedelta(seconds=60))

    gb10_rdma = load_rdma(args.rdma_so)
    hcas = [h.strip() for h in args.hcas.split(",") if h.strip()]
    comm = gb10_rdma.RdmaComm(rank, hcas, 3, 4 * 1024 * 1024, 4096, 19, 2, False, True)
    store.set(f"rdma_m_{rank}", comm.local_handshake())
    comm.connect(store.get(f"rdma_m_{1 - rank}"))
    dist.barrier()

    data = torch.load(args.fixture, map_location="cpu", weights_only=True)
    scrub = torch.empty(128 * 1024**2, device=device, dtype=torch.uint8)
    sync_t = torch.zeros(16, device=device, dtype=torch.bfloat16)
    sync_o = torch.empty_like(sync_t)

    def device_sync():
        comm.all_reduce_bf16(sync_t, sync_o)

    try:
        with ExitStack() as stack, torch.no_grad():
            reader = Weights(args.weights, device, stack)
            for layer in (0, 19, 39):
                prefix = f"model.language_model.layers.{layer}.mlp."
                single = CompressedInt4Experts(reader, prefix) if rank == 0 else None
                ep_contig = CompressedInt4Experts(reader, prefix, expert_rank=rank)
                ep_inter = InterleavedInt4Experts(reader, prefix, expert_rank=rank)
                tp2 = TPInt4Experts(reader, prefix, tp_rank=rank)
                # Shared expert full and TP=2
                sh_gate = reader.get(prefix + "shared_expert_gate.weight")
                sh_gu_full = reader.packed([prefix + "shared_expert.gate_proj.weight", prefix + "shared_expert.up_proj.weight"])
                sh_dn_full = reader.get(prefix + "shared_expert.down_proj.weight")
                s_slice = slice(256 * rank, 256 * (rank + 1))
                sh_gu_tp = torch.cat([
                    reader.tensor(prefix + "shared_expert.gate_proj.weight")[s_slice],
                    reader.tensor(prefix + "shared_expert.up_proj.weight")[s_slice],
                ], dim=0).to(device)
                sh_dn_tp = reader.tensor(prefix + "shared_expert.down_proj.weight")[:, s_slice].contiguous().to(device)

                hc = HyperConnection(reader, f"model.language_model.layers.{layer}.mlp_hyper_connection.")

                if rank == 0:
                    print(f"\n================ LAYER {layer} ================", flush=True)
                for label in ("c1", "c8"):
                    x, probs, ids = [t.to(device) for t in data[label][f"target{layer}"]]
                    streams = torch.randn((len(x), 8192), device=device, dtype=torch.bfloat16)
                    inj = torch.randn((len(x), 4), device=device, dtype=torch.bfloat16)
                    out_bf16 = torch.empty_like(x)
                    out_streams = torch.empty_like(streams)
                    stream2 = torch.cuda.Stream(device=device)

                    # Reference single-node output (routed + shared)
                    ref_routed = torch.empty_like(x)
                    ref_full = torch.empty_like(x)
                    if rank == 0:
                        r0, t_single_routed = capture_and_time(lambda: single(x, probs, ids), scrub, 24)
                        ref_routed.copy_(r0)
                        def single_moe_full():
                            r = single(x, probs, ids)
                            sh = F.linear(ops.swiglu(F.linear(x, sh_gu_full)), sh_dn_full)
                            return merge_shared(r, sh, F.linear(x, sh_gate))
                        f0, t_single_moe = capture_and_time(single_moe_full, scrub, 24)
                        ref_full.copy_(f0)
                    else:
                        t_single_routed = t_single_moe = 0.0
                    dist.broadcast(ref_routed, src=0)
                    dist.broadcast(ref_full, src=0)

                    # Routed only variants (with RDMA BF16 vs FP32)
                    def run_ep_c_fp32():
                        p = ep_contig(x, probs, ids)
                        comm.all_reduce_fp32_to_bf16(p, out_bf16)
                        return out_bf16

                    def run_ep_c_bf16():
                        p = ep_contig(x, probs, ids).bfloat16()
                        comm.all_reduce_bf16(p, out_bf16)
                        return out_bf16

                    def run_ep_i_bf16():
                        p = ep_inter(x, probs, ids).bfloat16()
                        comm.all_reduce_bf16(p, out_bf16)
                        return out_bf16

                    def run_tp2_fp32():
                        p = tp2(x, probs, ids)
                        comm.all_reduce_fp32_to_bf16(p, out_bf16)
                        return out_bf16

                    def run_tp2_bf16():
                        p = tp2(x, probs, ids).bfloat16()
                        comm.all_reduce_bf16(p, out_bf16)
                        return out_bf16

                    # Full MoE + HC combine: TP=2 shared fused vs Overlapped replicated shared
                    def run_full_ep_i_tp_shared_bf16():
                        p = ep_inter(x, probs, ids)
                        sh = F.linear(ops.swiglu(F.linear(x, sh_gu_tp)), sh_dn_tp)
                        g = F.linear(x, sh_gate)
                        comm.all_reduce_moe_hc_combine(p, sh, g, streams, inj, out_streams, True)
                        return out_streams

                    def run_full_tp2_tp_shared_bf16():
                        p = tp2(x, probs, ids)
                        sh = F.linear(ops.swiglu(F.linear(x, sh_gu_tp)), sh_dn_tp)
                        g = F.linear(x, sh_gate)
                        comm.all_reduce_moe_hc_combine(p, sh, g, streams, inj, out_streams, True)
                        return out_streams

                    def run_full_ep_i_overlap_shared_bf16():
                        # Start shared expert on stream2 while routed runs or while RDMA runs!
                        # Actually: run routed -> launch RDMA on stream2 -> run full shared on main stream -> wait!
                        # Wait: our RDMA kernels launch on current stream. Launch RDMA on stream2, shared on stream0!
                        p = ep_inter(x, probs, ids).bfloat16()
                        ev_p = torch.cuda.Event()
                        ev_p.record()
                        with torch.cuda.stream(stream2):
                            stream2.wait_event(ev_p)
                            comm.all_reduce_bf16(p, out_bf16)
                            ev_ar = torch.cuda.Event()
                            ev_ar.record()
                        sh = F.linear(ops.swiglu(F.linear(x, sh_gu_full)), sh_dn_full)
                        g = F.linear(x, sh_gate)
                        torch.cuda.current_stream().wait_event(ev_ar)
                        merged = merge_shared(out_bf16, sh, g)
                        return HyperConnection.combine(streams, merged, inj)

                    results = {}
                    for name, fn in (
                        ("ep_contig_fp32", run_ep_c_fp32),
                        ("ep_contig_bf16", run_ep_c_bf16),
                        ("ep_inter_bf16", run_ep_i_bf16),
                        ("tp2_fp32", run_tp2_fp32),
                        ("tp2_bf16", run_tp2_bf16),
                    ):
                        out, t = capture_and_time(fn, scrub, 24, device_sync)
                        err = (out.float() - ref_routed.float()).norm() / ref_routed.float().norm().clamp_min(1e-12)
                        results[name] = (t, err.item())

                    full_results = {}
                    for name, fn in (
                        ("FULL_ep_inter+tp_sh+hc", run_full_ep_i_tp_shared_bf16),
                        ("FULL_tp2+tp_sh+hc", run_full_tp2_tp_shared_bf16),
                        ("FULL_ep_inter+ovlp_sh+hc", run_full_ep_i_overlap_shared_bf16),
                    ):
                        _, t = capture_and_time(fn, scrub, 24, device_sync)
                        full_results[name] = t

                    # Also measure HyperConnection.mix alone on rank 0
                    _, t_hc_mix = capture_and_time(lambda: hc.mix(streams)[0], scrub, 24)

                    # Gather max(rank0, rank1) timing
                    all_res = [None, None]
                    dist.all_gather_object(all_res, (results, full_results))
                    if rank == 0:
                        contig_cnt = [int(((ids // 128) == r).sum()) for r in (0, 1)]
                        inter_cnt = [int(((ids % 2) == r).sum()) for r in (0, 1)]
                        print(f"  [{label.upper()}] rows={len(x)}  contig_load={contig_cnt}  inter_load={inter_cnt}", flush=True)
                        print(f"    Single-GPU routed={t_single_routed:6.1f} us | Single-GPU full_moe={t_single_moe:6.1f} us | HC.mix={t_hc_mix:5.1f} us", flush=True)
                        for k in results:
                            t_max = max(all_res[0][0][k][0], all_res[1][0][k][0])
                            err = all_res[0][0][k][1]
                            sp = t_single_routed / t_max
                            print(f"    {k:20s}: {t_max:6.1f} us ({sp:.2f}x vs 1-GPU routed)  rel_L2={err:.2e}", flush=True)
                        for k in full_results:
                            t_max = max(all_res[0][1][k], all_res[1][1][k])
                            print(f"    {k:26s}: {t_max:6.1f} us", flush=True)
                del single, ep_contig, ep_inter, tp2
                torch.cuda.empty_cache()
    finally:
        comm.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
