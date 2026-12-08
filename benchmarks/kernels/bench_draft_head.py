"""Measure two dense or shortlist MTP heads, including one verifier shortlist selection."""

import argparse
import json
from pathlib import Path
import statistics

import torch
from safetensors import safe_open

from gb10infer import ops
from gb10infer.model import project


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prefix", type=int, default=32768)
    a = p.parse_args()
    if not 0 < a.prefix < 248320:
        p.error("the vocabulary prefix must be strictly between 0 and 248320")
    torch.manual_seed(387)
    key = "lm_head.weight"
    shard = json.loads((a.model / "model.safetensors.index.json").read_text())["weight_map"][key]
    with safe_open(str(a.model / shard), framework="pt") as f:
        head = f.get_tensor(key).cuda()
    report = {"model": a.model.name, "prefix": a.prefix, "cases": {}}
    for n in (1, 8):
        h, h2 = (torch.randn(n, 4096, device="cuda", dtype=head.dtype) for _ in range(2))
        target = project(torch.randn_like(h), head)
        rows = torch.arange(n, device="cuda")
        def dense():
            return [project(x, head).argmax(-1) for x in (h, h2)]
        def reduced():
            ids = ops.draft_candidates(target, rows, a.prefix)
            return [ops.score_draft_candidates(x, head, ids, project(x, head[:a.prefix])) for x in (h, h2)]
        ids = ops.draft_candidates(target, rows, a.prefix)
        all_ids = torch.cat((torch.arange(a.prefix, device="cuda").expand(n, -1), ids), 1)
        for x, got in zip((h, h2), reduced()):
            reference = project(x, head).gather(1, all_ids)
            # A final BF16 tie may move by one ULP between cuBLAS and a row-wise dot.
            got_score = project(x, head).gather(1, got[:, None])[:, 0]
            torch.testing.assert_close(got_score, reference.max(1).values, atol=1e-3, rtol=.008)
        graphs = {}
        times = {"dense": [], "reduced": []}
        for name, fn in (("dense", dense), ("reduced", reduced)):
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            g.replay()
            graphs[name] = g
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for rep in range(10):
            for name in (("dense", "reduced") if rep % 2 == 0 else ("reduced", "dense")):
                graphs[name].replay()
                start.record()
                for _ in range(6):
                    graphs[name].replay()
                end.record()
                end.synchronize()
                times[name].append(start.elapsed_time(end) / 6)
        report["cases"][n] = {"milliseconds_per_two_proposals": times, "tail_ids_per_request": ids.shape[1]}
        print(n, {k: statistics.median(v) for k, v in times.items()}, flush=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
