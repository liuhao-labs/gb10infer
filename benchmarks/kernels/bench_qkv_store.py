"""Qwen3.5-9B Q/K Gemma RMSNorm, partial RoPE and paged K/V writes on GB10."""

import argparse
import json
import random
import statistics
from pathlib import Path

import torch
from flashinfer.norm import gemma_rmsnorm
from flashinfer.rope import apply_rope_with_cos_sin_cache_inplace
from safetensors import safe_open

from gb10infer.ops import _qkv_rope


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    torch.manual_seed(919)
    rng = random.Random(16)
    index = json.loads((a.model / "model.safetensors.index.json").read_text())["weight_map"]
    weights = []
    for s in ("q", "k"):
        key = f"model.language_model.layers.3.self_attn.{s}_norm.weight"
        with safe_open(str(a.model / index[key]), framework="pt") as f:
            weights.append(f.get_tensor(key).cuda())
    wq, wk = weights
    theta = torch.arange(8192, device="cuda")[:, None] / (1e7 ** (torch.arange(0, 64, 2, device="cuda") / 64.))
    cos, sin = theta.cos().bfloat16(), theta.sin().bfloat16()
    trig = torch.cat((cos.float(), sin.float()), dim=-1)
    results = []
    for n, slots in ((1, 1), (8, 1), (256, 1), (256, 8)):
        projs = [torch.randn((n, 10240), device="cuda", dtype=torch.bfloat16) for _ in range(slots)]
        positions = torch.arange(2047, 2047+n, device="cuda")
        # Shuffle whole physical pages. Logical positions include a nonzero prefix.
        address = torch.randperm(64, device="cuda")[torch.arange(n, device="cuda") // 16] * 16
        address = (address + torch.arange(n, device="cuda") % 16).int()
        address64 = address.long()
        destinations = {}
        for name in ("native", "separate"):
            k = torch.zeros((1024, 4, 256), device="cuda", dtype=torch.bfloat16)
            destinations[name] = (torch.empty((n, 16, 256), device="cuda", dtype=k.dtype), k, torch.zeros_like(k))

        def fused(x):
            q, k, v = destinations["native"]
            _qkv_rope[(n, 20)](x, wq, wk, cos, sin, positions, address, q, k, v)

        def separate(x):
            q, k, v = destinations["separate"]
            q0 = x[:, :8192].view(n, 16, 512)[:, :, :256].contiguous()
            k0 = x[:, 8192:9216].reshape(n, 4, 256).contiguous()
            v0 = x[:, 9216:].reshape(n, 4, 256)
            gemma_rmsnorm(q0.flatten(0, 1), wq, 1e-6, out=q.flatten(0, 1))
            normalized_k = gemma_rmsnorm(k0.flatten(0, 1), wk, 1e-6).reshape_as(k0)
            apply_rope_with_cos_sin_cache_inplace(positions, q.view(n, -1), normalized_k.view(n, -1), 256, trig)
            k.index_copy_(0, address64, normalized_k)
            v.index_copy_(0, address64, v0)

        methods = {"native": fused, "separate": separate}
        graphs = {}
        for name, fn in methods.items():
            for x in projs:
                fn(x)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for j in range(32):
                    fn(projs[j % slots])
            g.replay()
            graphs[name] = g
        errors = []
        for own, lib in zip(destinations["native"], destinations["separate"]):
            torch.testing.assert_close(own.float(), lib.float(), atol=.035, rtol=.012)
            errors.append((own.float() - lib.float()).abs().max().item())
        times = {name: [] for name in methods}
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(9):
            names = list(methods)
            rng.shuffle(names)
            for name in names:
                graphs[name].replay()
                samples = []
                for _ in range(5):
                    start.record()
                    graphs[name].replay()
                    end.record()
                    end.synchronize()
                    samples.append(1000 * start.elapsed_time(end) / 32)
                times[name].append(statistics.median(samples))
        results.append({"rows": n, "projection_buffers": slots, "round_medians_us": times,
                        "median_us": {k: statistics.median(v) for k, v in times.items()},
                        "max_abs_qkv": errors})
        print(n, slots, results[-1]["median_us"], flush=True)
    a.output.write_text(json.dumps({"model_revision": a.model.name, "tests": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
