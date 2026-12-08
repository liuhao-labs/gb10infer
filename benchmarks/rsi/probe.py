"""Profile one real prompt after warmup, separately from all timed HTTP requests."""
import json
import os
import sys
import time
from pathlib import Path

import torch
from gb10infer.protocol import SamplingParams
from gb10infer.tokenization import load_tokenizer
from serve import BatchEngine


def trace(engine, prompt, length):
    rid = engine.add_request(prompt, SamplingParams(max_new_tokens=length, ignore_eos=True))
    emitted = 0
    while engine.has_unfinished:
        for event in engine.step():
            if event.request_id == rid:
                emitted += len(event.token_ids)
        yield emitted


@torch.inference_mode()
def main():
    options = json.loads(os.environ["RSI_OPTIONS"])
    model = options["model_path"]
    sys.path.insert(0, "/candidate")
    from engine import build
    backend = build(model, options)
    engine = backend if hasattr(backend, "step") else BatchEngine(backend, options, load_tokenizer(Path(model)))
    row = json.load(sys.stdin)
    limit = min(16, options["tokens"], options["context"] - len(row["ids"]))
    try:
        list(trace(engine, row["ids"], limit))
        torch.cuda.synchronize()
        iterator = trace(engine, row["ids"], limit)
        first = next(iterator)
        torch.cuda.synchronize()
        while first == 0:
            first = next(iterator)
            torch.cuda.synchronize()
        before = time.perf_counter()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            rest = list(iterator)
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - before
        events = prof.key_averages()
        def top(field):
            selected = sorted(events, key=lambda e: getattr(e, field), reverse=True)[:10]
            return [{"op": e.key, "calls": e.count, "total_us": round(getattr(e, field), 1)}
                    for e in selected if getattr(e, field) > 0]
        print(json.dumps({"input_tokens": len(row["ids"]), "decode_tokens": (rest[-1] if rest else first)-first,
                          "profiled_seconds": elapsed, "cpu_self": top("self_cpu_time_total"),
                          "cuda_self": top("self_device_time_total")}))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
