"""Inject a long prefill after four requests have started decoding."""

import argparse
import json
import time
from pathlib import Path

from gb10infer import Engine, SamplingParams


def run(e, prompts, long_prompt):
    old = [e.add_request(x, SamplingParams(max_new_tokens=40, ignore_eos=True)) for x in prompts]
    recent, output, gaps = {}, {rid: [] for rid in old}, []
    arriving = None
    start = time.perf_counter()
    before = e.metrics.copy()
    while e.has_unfinished:
        if arriving is None and all(len(output[rid]) >= 2 for rid in old):
            injected = time.perf_counter()
            arriving = e.add_request(long_prompt, SamplingParams(max_new_tokens=1, ignore_eos=True))
            output[arriving] = []
        events = e.step()
        now = time.perf_counter()
        for ev in events:
            rid = ev.request_id
            if rid in old and arriving is not None and rid in recent:
                gaps.append(now - recent[rid])
            if rid == arriving:
                ttft = now - injected
            output[rid].extend(ev.token_ids)
            recent[rid] = now
    assert all(len(output[rid]) == 40 for rid in old) and len(output[arriving]) == 1
    return {"max_existing_gap_s": max(gaps), "joining_ttft_s": ttft, "elapsed_s": now - start,
            "output_tokens": sum(map(len, output.values())), "tokens": list(output.values()),
            "scheduler": dict(e.metrics - before)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--baseline-json", required=True, type=Path)
    p.add_argument("--length", type=int, default=8192)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    prompts = json.loads(a.baseline_json.read_text())["prompts"][:4]
    e = Engine(a.model, max_model_len=max(256, a.length + 1), max_seqs=5,
               token_budget=a.length + 4, chunk_size=a.chunk, mtp_depth=0, extension=a.extension)
    try:
        passage = e.tokenizer.encode("In the archive, each observation is recorded with its date and source. "
                                     "请根据记录核对时间和数量。\n", add_special_tokens=False)
        long_prompt = (passage * ((a.length + len(passage) - 1) // len(passage)))[:a.length]
        configs = (a.length, a.chunk)
        rows = []
        for i in range(a.rounds + 1):
            for chunk in (configs if i % 2 == 0 else reversed(configs)):
                e.chunk = chunk
                data = run(e, prompts, long_prompt)
                if i:
                    rows.append({"chunk": chunk, "round": i, **data})
                print(i, chunk, data["max_existing_gap_s"], data["joining_ttft_s"], flush=True)
        a.output.write_text(json.dumps({"input_tokens": a.length, "budget": a.length + 4,
                              "max_seqs": 5, "mtp_depth": 0, "rows": rows}, indent=2) + "\n")
    finally:
        e.close()


if __name__ == "__main__":
    main()
