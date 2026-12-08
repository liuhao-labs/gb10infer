"""Compare Qwen3.5-9B MTP input preparation and its following real FC on GB10."""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import random
import statistics
from pathlib import Path

import flashinfer
import torch
import torch.nn.functional as F
from safetensors import safe_open


def tensor_from_checkpoint(model, index, key):
    with safe_open(str(model / index[key]), framework="pt") as shard:
        return shard.get_tensor(key).cuda()


def reference(e, h, we, wh):
    def norm(x, w):
        x = x.double()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + w.double())).bfloat16()
    return torch.cat((norm(e, we), norm(h, wh)), dim=-1)


def check_bf16(y, ref):
    up = torch.nextafter(ref, torch.full_like(ref, torch.inf))
    down = torch.nextafter(ref, torch.full_like(ref, -torch.inf))
    assert torch.isfinite(y).all() and ((y == ref) | (y == up) | (y == down)).all()
    return (y == ref).double().mean().item()


def layout_checks(op, we, wh):
    shape = (3, 4096)
    make = lambda *dims: torch.randn(dims, device="cuda", dtype=torch.bfloat16)
    e = make(3, 4104)[:, :4096]
    h = make(3 * 4096 + 1)[1:].view(shape)
    strided_w = make(8192)[::2]
    for a, b, xw, hw in ((e, h, we, strided_w), (make(4096, 3).T, e, strided_w, wh)):
        check_bf16(op(a, b, xw, hw), reference(a, b, xw, hw))
    zeros = torch.zeros_like(e)
    check_bf16(op(zeros, h * 1e-6, we * 0 - 1, wh), reference(zeros, h * 1e-6, we * 0 - 1, wh))
    assert tuple(op(e[:0], h[:0], we, wh).shape) == (0, 8192)
    for invalid in ((e.float(), h, we, wh), (e, h[:1], we, wh), (e, h, we[:-1], wh)):
        try:
            op(*invalid)
        except RuntimeError:
            continue
        raise AssertionError("invalid input was accepted")
    compiled = torch.compile(lambda a, b: op(a, b, we, wh), fullgraph=True, dynamic=True)
    for n in (3, 5):
        a, b = make(n, 4096), make(n, 4096)
        check_bf16(compiled(a, b), reference(a, b, we, wh))


def residual_reference(x, r, w):
    summed = x.float() + r.float()
    values = summed.double()
    y = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6) * (1 + w.double())
    return y.bfloat16(), summed.bfloat16()


def residual_eager(x, r, w):
    summed = x.float() + r.float()
    normalized = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)
    return (normalized * (1 + w.float())).bfloat16(), summed.bfloat16()


def residual_checks(op, w):
    errors = {}
    compiled = torch.compile(lambda x, r: op(x, r, w), fullgraph=True, dynamic=True)
    for rows in (0, 1, 3, 8, 32, 512):
        x = torch.randn(rows, 4104, device="cuda", dtype=torch.bfloat16)[:, 1:4097]
        r = torch.randn(4096, rows, device="cuda", dtype=torch.bfloat16).T
        if rows >= 3:
            r[0].copy_(-x[0])
            r[1].mul_(1e-5)
        saved_x, saved_r = x.clone(), r.clone()
        ref, ref_r = residual_reference(x, r, w)
        y, next_r = op(x, r, w)
        assert y.shape == next_r.shape == (rows, 4096)
        assert torch.equal(next_r, ref_r)
        expected, expected_r = residual_eager(x, r, w)
        assert torch.equal(y, expected) and torch.equal(next_r, expected_r), f"eager parity failed at {rows} rows"
        if rows:
            errors[rows] = check_bf16(y, ref)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                yg, rg = op(x, r, w)
            yg.fill_(float("nan"))
            rg.fill_(float("nan"))
            graph.replay()
            check_bf16(yg, ref)
            assert torch.equal(rg, ref_r)
        if rows in (3, 8):
            yc, rc = compiled(x, r)
            check_bf16(yc, ref)
            assert torch.equal(rc, ref_r)
        assert torch.equal(x, saved_x) and torch.equal(r, saved_r)
    return errors


def time_graphs(methods, inputs, refs, repeats, rounds, fc, rng):
    graphs, exact, fc_error = {}, {}, {}
    for name, fn in methods.items():
        def call(pair):
            y = fn(*pair)
            return y if fc is None else F.linear(y, fc)
        for pair in inputs:
            call(pair)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        outputs = [None] * len(inputs)
        with torch.cuda.graph(graph):
            for i in range(repeats):
                slot = i % len(inputs)
                outputs[slot] = call(inputs[slot])
        for out in outputs:
            out.fill_(float("nan"))
        graph.replay()
        for out, ref in zip(outputs, refs):
            if fc is None:
                exact[name] = min(exact.get(name, 1.0), check_bf16(out, ref))
            else:
                projected = F.linear(ref, fc)
                torch.testing.assert_close(out.float(), projected.float(), atol=0.03, rtol=0.01)
                fc_error[name] = max(fc_error.get(name, 0), (out.float() - projected.float()).abs().max().item())
        graphs[name] = graph, outputs
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = {name: [] for name in methods}
    for _ in range(rounds):
        names = list(methods)
        rng.shuffle(names)
        for name in names:
            graph = graphs[name][0]
            graph.replay()
            samples = []
            for _ in range(5):
                start.record()
                graph.replay()
                stop.record()
                stop.synchronize()
                samples.append(start.elapsed_time(stop) * 1000 / repeats)
            times[name].append(statistics.median(samples))
    return {"calls_per_graph": repeats, "round_medians_us": times,
            "median_us": {k: statistics.median(v) for k, v in times.items()},
            "min_exact_fraction": exact, "max_fc_abs_error": fc_error}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "library", "plain-library", "upstream-triton", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1, help="method-order seed")
    args = parser.parse_args()
    torch.manual_seed(20261201)
    rng = random.Random(args.seed)
    torch.ops.load_library(str(args.library.resolve()))
    fused = torch.ops.gb10infer.mtp_norm_concat.default
    ptr = ctypes.c_void_p
    plain_launch = ctypes.CDLL(str(args.plain_library.resolve())).gb10_mtp_norm_concat
    plain_launch.argtypes = [ptr] * 5 + [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ptr]
    plain_launch.restype = ctypes.c_int
    spec = importlib.util.spec_from_file_location("upstream_pre_fc_norms", args.upstream_triton)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    we, wh, fc = [tensor_from_checkpoint(args.model, index, key) for key in (
        "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.fc.weight")]
    w = tensor_from_checkpoint(args.model, index, "model.language_model.layers.0.post_attention_layernorm.weight")
    assert we.shape == wh.shape == (4096,) and fc.shape == (4096, 8192)
    assert all(t.dtype == torch.bfloat16 for t in (we, wh, fc))
    layout_checks(fused, we, wh)
    residual_op = torch.ops.gb10infer.residual_rmsnorm.default
    residual_exact = residual_checks(residual_op, w)

    def plain(e, h):
        y = e.new_empty((e.shape[0], 8192))
        status = plain_launch(e.data_ptr(), h.data_ptr(), we.data_ptr(), wh.data_ptr(), y.data_ptr(),
                              e.shape[0], e.stride(0), h.stride(0), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"CUDA ablation failed: {status}")
        return y

    def separate(e, h):
        return torch.cat((flashinfer.norm.gemma_rmsnorm(e, we, 1e-6),
                          flashinfer.norm.gemma_rmsnorm(h, wh, 1e-6)), dim=-1)

    methods = {"separate_flashinfer_cat": separate, "upstream_triton": lambda e, h:
               upstream.fused_pre_fc_norms(e, h, we, wh, 1e-6), "fused_cuda": plain,
               "fused_ptx": lambda e, h: fused(e, h, we, wh)}
    cases = []
    residual_cases = []

    residual_methods = {"pytorch_eager": lambda x, r: residual_eager(x, r, w)[0],
                        "fused_ptx": lambda x, r: residual_op(x, r, w)[0]}
    for rows, slots in ((1, 1), (8, 1), (32, 1), (512, 1), (512, 8)):
        inputs = [(torch.randn((rows, 4096), device="cuda").bfloat16(),
                   torch.randn((rows, 4096), device="cuda").bfloat16()) for _ in range(slots)]
        refs = [reference(e, h, we, wh) for e, h in inputs]
        case = {"tokens": rows, "buffer_slots": slots,
                "prepare": time_graphs(methods, inputs, refs, 32, 7, None, rng)}
        if slots == 1:
            case["prepare_and_fc"] = time_graphs(methods, inputs, refs, 4, 7, fc, rng)
        cases.append(case)
        residual_refs = [residual_reference(x, r, w)[0] for x, r in inputs]
        for x, r in inputs:
            y, saved = residual_op(x, r, w)
            ey, es = residual_eager(x, r, w)
            assert torch.equal(y, ey) and torch.equal(saved, es), f"eager parity failed at {rows} rows"
        residual_cases.append({"tokens": rows, "buffer_slots": slots,
                               "timing": time_graphs(residual_methods, inputs, residual_refs, 32, 7, None, rng)})
    args.output.write_text(json.dumps({
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "flashinfer": flashinfer.__version__, "model_revision": args.model.name, "order_seed": args.seed,
        "binary_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (args.library, args.plain_library, args.upstream_triton)},
        "cases": cases, "residual_normalized_exact_fraction": residual_exact,
        "residual_cases": residual_cases,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
