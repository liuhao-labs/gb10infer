"""Sweep RDMA channel count, HostRegister vs HostAlloc, Relaxed Ordering, and Dual-Rail NCCL."""

import argparse
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist


def load_module(so_path):
    spec = importlib.util.spec_from_file_location("gb10_rdma", str(so_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def time_graph(fn, warmup=10, iters=150, reps_per_graph=40):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps_per_graph):
            fn()
    torch.cuda.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        times.append(1000.0 * start.elapsed_time(end) / reps_per_graph)
    return median(times), min(times), sorted(times)[int(0.95 * len(times))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rdma-so", type=Path, required=True)
    p.add_argument("--hcas", required=True)
    p.add_argument("--gid-index", type=int, default=3)
    p.add_argument("--skip-nccl", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    rendezvous = dist.rendezvous("env://", timeout=timedelta(seconds=60))
    store, rank, world = next(rendezvous)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=world, device_id=device,
                            timeout=timedelta(seconds=60))

    try:
        shapes = [
            ("C1_BF16_20KB", (5, 2048), torch.bfloat16),
            ("C1_FP32_40KB", (5, 2048), torch.float32),
            ("C8_BF16_160KB", (40, 2048), torch.bfloat16),
            ("C8_FP32_320KB", (40, 2048), torch.float32),
            ("PF_BF16_1MB", (256, 2048), torch.bfloat16),
        ]

        if not args.skip_nccl:
            if rank == 0:
                print(f"\n=== NCCL (HCA={os.environ.get('NCCL_IB_HCA')}, PROTO={os.environ.get('NCCL_PROTO', 'auto')}, ALGO={os.environ.get('NCCL_ALGO', 'auto')}) ===", flush=True)
            for name, shape, dtype in shapes:
                x = torch.randn(shape, device=device, dtype=dtype)
                med, mn, p95 = time_graph(lambda: dist.all_reduce(x))
                if rank == 0:
                    print(f"  NCCL {name:14s}: med={med:6.2f} us  min={mn:6.2f} us  p95={p95:6.2f} us", flush=True)

        gb10_rdma = load_module(args.rdma_so)
        hcas = [h.strip() for h in args.hcas.split(",") if h.strip()]

        configs = [
            ("HostAlloc+Relaxed", False, True),
            ("HostRegHuge+Relaxed", True, True),
        ]
        tag_id = 0
        for label, use_host_reg, relaxed in configs:
            tag_id += 1
            comm = gb10_rdma.RdmaComm(rank, hcas, args.gid_index, 4 * 1024 * 1024, 4096, 19, 4, use_host_reg, relaxed)
            store.set(f"m_{tag_id}_{rank}", comm.local_handshake())
            comm.connect(store.get(f"m_{tag_id}_{1 - rank}"))
            dist.barrier()

            for active_ch in (2, 4, 8):
                comm.set_active_channels(active_ch)
                dist.barrier()
                # Quick correctness check with this channel count
                torch.manual_seed(100 * active_ch + rank)
                a = torch.randn((40, 2048), device=device, dtype=torch.bfloat16)
                torch.manual_seed(100 * active_ch + (1 - rank))
                b = torch.randn((40, 2048), device=device, dtype=torch.bfloat16)
                out = torch.empty_like(a)
                comm.all_reduce_bf16(a, out)
                torch.cuda.synchronize()
                assert torch.equal(out, (a.float() + b.float()).bfloat16()), f"mismatch {label} ch={active_ch}"

                if rank == 0:
                    print(f"\n=== RDMA {label} (channels={active_ch} across {len(hcas)} rails) ===", flush=True)
                for name, shape, dtype in shapes:
                    x = torch.randn(shape, device=device, dtype=dtype)
                    out = torch.empty(shape, device=device, dtype=torch.bfloat16)
                    if dtype == torch.bfloat16:
                        med, mn, p95 = time_graph(lambda: comm.all_reduce_bf16(x, out))
                    else:
                        med, mn, p95 = time_graph(lambda: comm.all_reduce_fp32_to_bf16(x, out))
                    if rank == 0:
                        bw = (x.numel() * x.element_size() * 8) / (med * 1e3)
                        print(f"  {name:14s}: med={med:6.2f} us  min={mn:6.2f} us  p95={p95:6.2f} us  (~{bw:5.1f} Gbps uni)", flush=True)
            comm.close()
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
