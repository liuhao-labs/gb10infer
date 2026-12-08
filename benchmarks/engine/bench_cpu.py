"""Replay the frozen GB10 workloads with OS CPU clocks or trace a separate warmed round."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

REFERENCE = Path(__file__).resolve().parents[2] / "docs/research/results/qwen35-native-gb10.json"


def set_blocking_sync():
    # The primary context flags have to be set before the first CUDA library import.
    import ctypes
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    status = cuda.cuInit(0)
    if status:
        raise RuntimeError(f"cuInit failed with {status}")
    if cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDevicePrimaryCtxSetFlags_v2(device, 4):
        raise RuntimeError("could not set CU_CTX_SCHED_BLOCKING_SYNC before CUDA initialization")


def clocks():
    return time.perf_counter_ns(), time.thread_time_ns(), time.process_time_ns()


@contextmanager
def phases(engine):
    """Inclusive timings. Nested labels must not be summed."""
    import torch
    from gb10infer.cache import Batch
    records = defaultdict(lambda: [0, 0, 0])

    def timed(fn, name):
        def wrapper(*args, **kwargs):
            torch.cuda.nvtx.range_push(name)
            w, c = time.perf_counter_ns(), time.thread_time_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                rec = records[name]
                rec[0] += 1
                rec[1] += time.perf_counter_ns() - w
                rec[2] += time.thread_time_ns() - c
                torch.cuda.nvtx.range_pop()
        return wrapper

    with ExitStack() as stack:
        for obj, method, name in [(engine, "_schedule", "schedule"), (engine, "_advance", "advance"),
                                  (engine, "_draft", "draft"), (engine, "_admit", "admit"),
                                  (Batch, "__init__", "batch_metadata"), (engine.runner, "forward", "forward"),
                                  (engine.runner, "logits", "lm_head"), (torch.Tensor, "tolist", "tolist")]:
            stack.enter_context(patch.object(obj, method, timed(getattr(obj, method), name)))
        yield records


def measure(engine, prompts, params, gold):
    import torch
    torch.cuda.synchronize()
    start = clocks()
    out = engine.generate(prompts, params)
    torch.cuda.synchronize()
    dt = [(end - begin) / 1e6 for begin, end in zip(start, clocks())]
    if out != gold:
        raise ValueError(f"generated tokens differ from frozen output at batch {len(prompts)}")
    return dict(zip(("wall_ms", "thread_ms", "process_ms"), dt))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--extension", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--defer-gdn", action="store_true")
    p.add_argument("--draft-vocab-prefix", type=int, default=0)
    p.add_argument("--fp8", choices=("off", "draft", "linear"), default="off")
    p.add_argument("--workload", type=Path, help="32-token bench_native output with counting control for this mode")
    p.add_argument("--blocking-sync", action="store_true")
    p.add_argument("--sleep-on-readback", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--trace", action="store_true", help="one instrumented range per case, for Nsight Systems")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("rounds must be positive")
    if args.blocking_sync:
        set_blocking_sync()
    import torch
    from gb10infer import Engine, SamplingParams
    key = "native-" + ("eager" if args.eager else "graph") + "-2"
    ref = (json.loads(args.workload.read_text()) if args.workload
           else json.loads(REFERENCE.read_text())["offline_runs"][key])
    if args.workload and (ref["model_revision"] != args.model.name or ref["mtp_depth"] != 2 or
                          ref["eager"] != args.eager or ref.get("native_options", {}).get("fp8", "off") != args.fp8):
        p.error("workload and run configuration differ")
    e = Engine(args.model, max_model_len=1024, max_seqs=8, token_budget=512, chunk_size=256,
               mtp_depth=2, cuda_graphs=not args.eager, extension=args.extension,
               **({"fp8": args.fp8} if args.fp8 != "off" else {}),
               **({"defer_gdn": True} if args.defer_gdn else {}),
               **({"sleep_on_readback": True} if args.sleep_on_readback else {}),
               **({"draft_vocab_prefix": args.draft_vocab_prefix} if args.draft_vocab_prefix else {}))
    params = SamplingParams(max_new_tokens=32, ignore_eos=True)
    cases = {}
    for name, suite in (("mixed", ref), ("counting", ref["counting_control"])):
        for b in (1, 8):
            cases[f"{name}_{b}"] = (suite["prompts"][:b], suite["cases"][str(b)]["token_ids"])
    report = {"reference": args.workload.name if args.workload else key, "model": args.model.name, "trace": args.trace,
              "fp8": args.fp8,
              "defer_gdn": args.defer_gdn, "draft_vocab_prefix": args.draft_vocab_prefix,
              "blocking_sync": args.blocking_sync, "sleep_on_readback": args.sleep_on_readback, "cases": {}}
    try:
        for prompts, gold in cases.values():
            for _ in range(2):
                measure(e, prompts, params, gold)
        if args.trace:
            torch.cuda.cudart().cudaProfilerStart()
        for name, (prompts, gold) in cases.items():
            before = e.metrics.copy()
            if args.trace:
                with torch.cuda.nvtx.range("generation/" + name), phases(e) as records:
                    samples = [measure(e, prompts, params, gold)]
                report["cases"][name] = {"samples": samples, "phases_calls_wall_ns_thread_ns": dict(records)}
            else:
                samples = [measure(e, prompts, params, gold) for _ in range(args.rounds)]
                med = {k: statistics.median(row[k] for row in samples) for k in samples[0]}
                report["cases"][name] = {"samples": samples, "median": med,
                                         "output_tok_s": 1000 * sum(map(len, gold)) / med["wall_ms"]}
            report["cases"][name]["counters"] = dict(e.metrics - before)
            print(name, report["cases"][name], flush=True)
        if args.trace:
            torch.cuda.cudart().cudaProfilerStop()
    finally:
        e.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
