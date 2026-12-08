"""Probe the existing attention mask and the BF16 port of the two RMSNorm reducers."""

import argparse
import ctypes
import hashlib
import json
import random
import statistics
from pathlib import Path

import flashinfer
import torch
from flashinfer.norm import gemma_rmsnorm
from safetensors import safe_open


WIDTH = 4096
EPS = 1e-6
OPS_PER_GRAPH = 32
ROUNDS = 9
EVENT_SAMPLES = 5
KEY = "model.language_model.layers.0.input_layernorm.weight"
PTR = ctypes.c_void_p
INT = ctypes.c_int


def load_weight(model):
    cfg = json.loads((model / "config.json").read_text())["text_config"]
    assert (cfg["hidden_size"], cfg["rms_norm_eps"]) == (WIDTH, EPS)
    index = json.loads((model / "model.safetensors.index.json").read_text())
    with safe_open(str(model / index["weight_map"][KEY]), framework="pt") as part:
        weight = part.get_tensor(KEY)
    assert weight.shape == (WIDTH,) and weight.dtype == torch.bfloat16
    return weight.cuda()


def library_entry(library, name, arguments):
    fn = getattr(ctypes.CDLL(str(library.resolve())), name)
    fn.argtypes = arguments
    fn.restype = INT
    return fn


def check_error(code):
    if code:
        raise RuntimeError(f"CUDA launch returned {code}")


def probe_attention(library):
    launch = library_entry(library, "attention_launch", [PTR] * 4 + [INT] * 9 + [PTR] * 2)
    # Past length 2, followed by a chunk of two queries. A zero score makes the
    # output the mean of the visible V positions, exposing the mask convention.
    q = torch.zeros((1, 2, 16, 256), dtype=torch.float16, device="cuda")
    k = torch.zeros((1, 4, 4, 256), dtype=torch.float16, device="cuda")
    v = torch.arange(4, device="cuda", dtype=q.dtype).view(1, 4, 1, 1).expand_as(k).contiguous()
    y = torch.full_like(q, float("nan"))
    check_error(launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), y.data_ptr(),
                       1, 2, 4, 16, 4, 256, 1, 1, 1, torch.cuda.current_stream().cuda_stream, None))
    expected = torch.tensor([1.0, 1.5], dtype=y.dtype, device=y.device).view(1, 2, 1, 1)
    upper_left = torch.tensor([0.0, 0.5], dtype=y.dtype, device=y.device).view(1, 2, 1, 1)
    return {"observed": y[0, :, 0, 0].tolist(), "expected_suffix": expected.flatten().tolist(),
            "matches_upper_left": torch.equal(y, upper_left.expand_as(y)),
            "matches_suffix": torch.equal(y, expected.expand_as(y))}


def verify(output, reference):
    # Every result must equal the rounded FP64 reference or one adjacent BF16 value.
    up = torch.nextafter(reference, torch.full_like(reference, float("inf")))
    down = torch.nextafter(reference, torch.full_like(reference, -float("inf")))
    passed = torch.isfinite(output) & ((output == reference) | (output == up) | (output == down))
    if not passed.all().item():
        raise AssertionError(f"{(~passed).sum().item()} values outside 1 BF16 ULP")
    return {"exact_fraction": (output == reference).float().mean().item(),
            "max_abs_error": (output.float() - reference.float()).abs().max().item()}


def norm_case(rows, weight, launch, order, *, edge=False, slots=1):
    inputs = [torch.randn((rows, WIDTH), device="cuda").bfloat16() for _ in range(slots)]
    if edge:
        inputs[0][0].zero_()
        inputs[0][1].mul_(1e-6)
        inputs[0][2].mul_(256)
        weight = weight.clone()
        weight[::3] = -1
        weight[1::3] = 0
    references = []
    for x in inputs:
        xf = x.double()
        references.append((xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + EPS)
                           * (1 + weight.double())).bfloat16())
    gamma = 1 + weight.float()
    buffers = {name: [torch.empty_like(x) for x in inputs]
               for name in ("one_barrier", "cub", "flashinfer_gemma")}

    def custom(slot, name, cub):
        out = buffers[name][slot]
        check_error(launch(inputs[slot].data_ptr(), weight.data_ptr(), out.data_ptr(), rows, cub,
                           torch.cuda.current_stream().cuda_stream))
        return out

    def torch_eager(slot):
        values = inputs[slot].float()
        return (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + EPS) * gamma).bfloat16()

    def flashinfer_gemma(slot):
        return gemma_rmsnorm(inputs[slot], weight, EPS, out=buffers["flashinfer_gemma"][slot])

    methods = {"one_barrier": lambda s: custom(s, "one_barrier", 0),
               "cub": lambda s: custom(s, "cub", 1),
               "flashinfer_gemma": flashinfer_gemma, "torch_eager": torch_eager}
    checks = {name: verify(fn(0), references[0]) for name, fn in methods.items()}
    if edge:
        return checks
    graphs = {}
    for name, fn in methods.items():
        for i in range(max(8, slots)):
            fn(i % slots)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        outputs = [None] * slots
        with torch.cuda.graph(graph):
            for i in range(OPS_PER_GRAPH):
                slot = i % slots
                outputs[slot] = fn(slot)
        for result in outputs:
            result.fill_(float("nan"))
        graph.replay()
        replay = [verify(result, ref) for result, ref in zip(outputs, references)]
        checks[name] = {"exact_fraction": min(r["exact_fraction"] for r in replay),
                        "max_abs_error": max(r["max_abs_error"] for r in replay)}
        graphs[name] = graph, outputs

    samples = {name: [] for name in methods}
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(ROUNDS):
        names = list(methods)
        order.shuffle(names)
        for name in names:
            graph = graphs[name][0]
            graph.replay()
            times = []
            for _ in range(EVENT_SAMPLES):
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000 / OPS_PER_GRAPH)
            samples[name].append(statistics.median(times))
    return {"rows": rows, "buffer_slots": slots,
            "input_plus_output_bytes": 2 * slots * rows * WIDTH * weight.element_size(),
            "median_us": {k: statistics.median(v) for k, v in samples.items()},
            "round_medians_us": samples, "checks": checks}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "norm-lib", "attention-lib", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--order-seed", type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(20261201)
    order = random.Random(args.order_seed)
    launch = library_entry(args.norm_lib, "qwen35_norm", [PTR, PTR, PTR, INT, INT, PTR])
    weight = load_weight(args.model)
    result = {"model_revision": args.model.name, "weight": KEY, "torch": str(torch.__version__),
              "cuda_runtime": torch.version.cuda, "flashinfer": flashinfer.__version__,
              "device": torch.cuda.get_device_name(), "seed": 20261201, "order_seed": args.order_seed,
              "width": WIDTH, "eps": EPS, "ops_per_graph": OPS_PER_GRAPH,
              "rounds": ROUNDS, "event_samples": EVENT_SAMPLES,
              "lib_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (args.norm_lib, args.attention_lib)},
              "attention_mask_fp16": probe_attention(args.attention_lib),
              "rmsnorm_edge_cases": norm_case(3, weight, launch, order, edge=True),
              "rmsnorm_bf16": [norm_case(n, weight, launch, order, slots=slots)
                               for n, slots in ((1, 1), (8, 1), (32, 1), (512, 1), (512, 16))]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
