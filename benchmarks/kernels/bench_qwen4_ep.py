"""Run with two torch.distributed ranks, one GB10 per host, using the frozen Qwen4 verifier routes."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
from statistics import median
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors import safe_open

from gb10infer.model import Weights
from gb10infer.moe import CompressedInt4Experts
from gb10infer.nvfp4_moe import NVFP4Experts, NVFP4ExpertShard


def capture(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    return graph, output


def check_routes(graphs, prefix, x, ids, original, rank, partitioned_reference=None):
    # Replay the same graph across rank boundaries, including when a rank has no work.
    checks = {}
    for label, route in (("rank0_only", list(range(120, 128))), ("rank1_only", list(range(128, 136))),
                         ("boundaries", [0, 1, 126, 127, 128, 129, 254, 255]), ("recorded", None)):
        ids.copy_(original if route is None else ids.new_tensor(route).expand_as(ids))
        graph, actual = graphs[prefix + "ep2"]
        graph.replay()
        reference = torch.empty_like(x)
        if rank == 0:
            graph, output = graphs[prefix + "single"]
            graph.replay()
            reference.copy_(output)
        dist.broadcast(reference, src=0)
        values = reference.float()
        error = (actual.float() - values).abs()
        row_l2 = error.norm(dim=1) / values.norm(dim=1).clamp_min(1e-12)
        row_peak = error.amax(dim=1) / values.abs().amax(dim=1).clamp_min(1e-12)

        def message(detail):
            return f"{prefix}{label} on rank {rank}: {detail}"

        if partitioned_reference is not None:
            serial = torch.empty_like(x)
            if rank == 0:
                serial.copy_(partitioned_reference())
            dist.broadcast(serial, src=0)
            torch.testing.assert_close(actual, serial, rtol=0, atol=0, msg=message)
        if partitioned_reference is None or label in ("rank0_only", "rank1_only"):
            torch.testing.assert_close(actual, reference, rtol=.008, atol=2e-5, msg=message)
        else:
            # Marlin's split-K schedule depends on the number of retained expert tiles.
            # Cancellation in the top-8 sum can magnify relative differences near zero.
            # Bound the per-token RMS and peak drift relative to the whole bank by one BF16 epsilon.
            eps = torch.finfo(x.dtype).eps
            torch.testing.assert_close(row_l2, torch.zeros_like(row_l2), rtol=0, atol=eps, msg=message)
            torch.testing.assert_close(row_peak, torch.zeros_like(row_peak), rtol=0, atol=eps, msg=message)
        checks[label] = dict(unequal=int(torch.count_nonzero(error)), max_abs=error.max().item(),
                             relative_l2=(error.norm() / values.norm().clamp_min(1e-12)).item(),
                             max_row_relative_l2=row_l2.max().item(), max_row_relative_peak=row_peak.max().item())
        if partitioned_reference is not None:
            checks[label]["serial_shards_unequal"] = int(torch.count_nonzero(actual != serial))
    return checks


def replay_case(shard, baseline, args, fixture, rank, scrub, w4a16=None):
    x, probabilities, ids = [t.cuda() for t in fixture]
    original = ids.clone()
    buffer = torch.zeros_like(x, dtype=torch.float32)

    def ep(bank):
        partial = bank(x, probabilities, ids)
        dist.all_reduce(partial)
        return partial.to(x.dtype)

    def communication():
        dist.all_reduce(buffer)
        return buffer

    functions = dict(single=lambda: baseline(x, probabilities, ids), local=lambda: shard(x, probabilities, ids),
                     allreduce=communication, ep2=lambda: ep(shard))
    if w4a16 is not None:
        int_shard, int_baseline, other_shard = w4a16
        functions.update(w4a16_single=lambda: int_baseline(x, probabilities, ids),
                         w4a16_local=lambda: int_shard(x, probabilities, ids), w4a16_ep2=lambda: ep(int_shard))
    graphs = {}
    for name, fn in functions.items():
        if not name.endswith("single") or rank == 0:
            graphs[name] = capture(fn)
        dist.barrier()
    checks = check_routes(graphs, "", x, ids, original, rank)
    if w4a16 is not None:
        def serial_shards():
            return (int_shard(x, probabilities, ids) + other_shard(x, probabilities, ids)).to(x.dtype)

        checks = dict(nvfp4=checks, w4a16=check_routes(graphs, "w4a16_", x, ids, original, rank, serial_shards))

    # When timing after device readiness, exclude any skew between host launches.
    ready = torch.zeros(1, device=x.device)
    timed = {}
    for name, fn in functions.items():
        start, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if args.timing == "device":
                dist.all_reduce(ready)
            start.record()
            if name in graphs:
                fn()
            end.record()
        timed[name] = graph, start, end
        dist.barrier()
    times = {name: [] for name in functions}
    names = list(functions)
    for i in range(args.samples):
        # Rotate the first variant and alternate the direction.
        order = names[i % len(names):] + names[:i % len(names)]
        for name in (order if i % 2 == 0 else reversed(order)):
            scrub.zero_()
            torch.cuda.synchronize()
            dist.barrier()
            graph, start, end = timed[name]
            graph.replay()
            end.synchronize()
            if name in graphs:
                times[name].append(1000 * start.elapsed_time(end))
    reports = [None, None]
    dist.all_gather_object(reports, dict(host=socket.gethostname(), times_us=times, checks=checks))
    if rank == 0:
        summary = {}
        for name in names:
            samples = reports[0]["times_us"][name]
            if not name.endswith("single"):
                samples = [max(a, b) for a, b in zip(samples, reports[1]["times_us"][name], strict=True)]
            summary[name] = median(samples)
        return dict(ranks=reports, median_us=summary, collective_bytes=buffer.numel() * buffer.element_size(),
                    assignments=[int(((original // 128) == i).sum()) for i in range(2)])


def weight_reader(path, device, stack):
    if path.is_dir():
        return Weights(path, device, stack)
    shard_file = stack.enter_context(safe_open(str(path), framework="pt"))
    return SimpleNamespace(device=device, tensor=shard_file.get_tensor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Qwen4 NVFP4 snapshot or layer safetensors")
    parser.add_argument("--compare-w4a16", type=Path, help="interleave W4A16 on the same routes and GPUs")
    parser.add_argument("--fixture", type=Path, required=True, help="fixed-w4a16.pt from the quant-gap archive")
    parser.add_argument("--layer", type=int, choices=(0, 19, 39), default=0)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--timing", choices=("device", "host"), default="device",
                        help="time after a device collective or after each host submits its graph")
    parser.add_argument("--verify-library", type=Path, help="optional prebuilt gb10infer NVFP4 verification op")
    parser.add_argument("--output", type=Path, required=True, help="rank zero writes the result here")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=120))
    try:
        if dist.get_world_size() != 2:
            raise ValueError("launch one process on each of two GB10s")
        rank = dist.get_rank()
        with ExitStack() as stack, torch.no_grad():
            reader = weight_reader(args.weights, device, stack)
            if args.verify_library:
                torch.ops.load_library(str(args.verify_library))
                stack.enter_context(patch("gb10infer.nvfp4_moe.load_verify_mm",
                                          return_value=torch.ops.gb10infer.nvfp4_verify_mm))
            prefix = f"model.language_model.layers.{args.layer}.mlp."
            shard = NVFP4ExpertShard(reader, prefix, rank)
            baseline = NVFP4Experts(reader, prefix) if rank == 0 else None
            w4a16 = None
            if args.compare_w4a16:
                int_reader = weight_reader(args.compare_w4a16, device, stack)
                w4a16 = (CompressedInt4Experts(int_reader, prefix, expert_rank=rank),
                         CompressedInt4Experts(int_reader, prefix) if rank == 0 else None,
                         CompressedInt4Experts(int_reader, prefix, expert_rank=1) if rank == 0 else None)
            data = torch.load(args.fixture, map_location="cpu", weights_only=True)
            scrub = torch.empty(128 * 1024**2, device=device, dtype=torch.uint8)
            result = dict(layer=args.layer, samples=args.samples, timing=args.timing + "_ready",
                          torch_version=str(torch.__version__),
                          nccl_version=torch.cuda.nccl.version(), cases={})
            for label in ("c1", "c8"):
                result["cases"][label] = replay_case(shard, baseline, args, data[label][f"target{args.layer}"],
                                                     rank, scrub, w4a16)
                if rank == 0:
                    print(label, result["cases"][label]["median_us"], flush=True)
            if rank == 0:
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except Exception as error:
        # A failed check can hold a captured NCCL graph through its traceback.
        # Release those frames before the communicator waits on graph destruction.
        traceback.print_exc()
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
