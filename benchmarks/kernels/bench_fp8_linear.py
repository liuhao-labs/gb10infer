"""Benchmark Qwen3.5-9B's real projection weights and profile a gate/up projection."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics

import torch

from gb10infer.model import FP8Weight, Weights, project
from gb10infer.ops import row_fp8, swiglu, swiglu_fp8


def graph_times(methods, calls_per_graph=1):
    graphs = {}
    for name, fn in methods.items():
        fn()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(calls_per_graph):
                fn()
        g.replay()
        graphs[name] = g
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = {key: [] for key in graphs}
    for j in range(8):
        order = list(graphs) if j % 2 == 0 else reversed(graphs)
        for mode in order:
            graphs[mode].replay()
            start.record()
            for _ in range(8):
                graphs[mode].replay()
            end.record()
            end.synchronize()
            times[mode].append(start.elapsed_time(end) / (8 * calls_per_graph))
    return times


def activation_bench():
    results = {}
    for rows in (1, 2, 3, 8, 16, 24, 32, 64, 128, 256, 512):
        x = torch.randn(rows, 24576, dtype=torch.bfloat16, device="cuda")
        split = lambda: row_fp8(swiglu(x))
        fused = lambda: swiglu_fp8(x)
        q, s = split()
        fq, fs = fused()
        if not torch.equal(q.view(torch.uint8), fq.view(torch.uint8)) or not torch.equal(s, fs):
            raise AssertionError(f"SwiGLU-to-E4M3 outputs differ at {rows} rows")
        times = graph_times({"split": split, "fused": fused}, calls_per_graph=12)
        results[rows] = {"rounds_ms": times, "median_us": {k: statistics.median(v) * 1000 for k, v in times.items()}}
        print(rows, results[rows]["median_us"], flush=True)
    return results


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--profile", action="store_true", help="emit one CUDA profiler range for Nsight Compute")
    p.add_argument("--profile-rows", type=int, default=3, help="rows in the profiled gate/up projection")
    p.add_argument("--swiglu", action="store_true", help="time the split and fused FP8 activation paths")
    a = p.parse_args()
    if not (a.profile or a.output) or a.profile_rows < 1:
        p.error("select --output or --profile and use a positive row count")
    torch.manual_seed(512)
    if a.swiglu:
        if a.profile or not a.output:
            p.error("--swiglu requires --output and a separate run from --profile")
        a.output.write_text(json.dumps(activation_bench(), indent=2) + "\n")
        return
    root = "model.language_model.layers.0."
    groups = {"gate_up": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",),
              "gdn_proj": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
                           "linear_attn.in_proj_a"), "gdn_out": ("linear_attn.out_proj",)}
    output = {}
    with ExitStack() as stack:
        weights = Weights(a.model, torch.device("cuda:0"), stack)
        for name, names in groups.items():
            dense = weights.packed([root + key + ".weight" for key in names])
            packed = FP8Weight(dense)
            shape = list(dense.shape)
            for m in ((a.profile_rows,) if a.profile else (1, 3, 8, 24, 128)):
                x = torch.randn(m, shape[1], dtype=torch.bfloat16, device="cuda")
                reference, y = project(x, dense), project(x, packed)
                cos = torch.nn.functional.cosine_similarity(reference.float(), y.float())
                if not torch.isfinite(y).all() or cos.min().item() < .99:
                    raise AssertionError((name, m, cos))
                if a.profile:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    project(x, dense)
                    project(x, packed)
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                    return
                prepared, scale = row_fp8(x)
                times = graph_times({"bf16": lambda: project(x, dense), "fp8": lambda: project(x, packed),
                                     "fp8_gemm_only": lambda: torch._scaled_mm(prepared, packed.data.T, scale,
                                                                                 packed.scale.T, out_dtype=torch.bfloat16)})
                output[f"{name}/{m}"] = {"shape_nk": shape, "rows": m, "cos_min": cos.min().item(),
                                          "rounds_ms": times,
                                          "median_ms": {k: statistics.median(t) for k, t in times.items()}}
                print(name, m, output[f"{name}/{m}"]["median_ms"], flush=True)
    a.output.write_text(json.dumps({"revision": a.model.name, "cases": output}, indent=2) + "\n")


if __name__ == "__main__":
    main()
