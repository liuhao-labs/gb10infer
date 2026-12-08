"""GB10 kernel probe using Qwen4 weights and layer-0 routes from eight public prompts."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import time

import torch
import torch.nn.functional as F

from gb10infer import ops
from gb10infer.cache import Batch, HybridCache
from gb10infer.model import Weights, project
from gb10infer.qwen4 import Qwen4Layer


def inputs(layer, embed, tasks, continuations, c):
    # Rebuild the first-layer state through the prompt and 27 generated tokens.
    # Measure the next five generated tokens with the shape used by verification.
    cache = HybridCache(c, 512, 4, c * 32, torch.device("cuda"), defer_gdn=True,
                        long_verify=True, kv_heads=2, attention_layers=1, gdn_layers=1)
    selected = [task["ids"] + continuations[task["key"]] for task in tasks[:c]]
    slots = [cache.acquire(len(ids)) for ids in selected]

    def run(rows, ids):
        streams = F.embedding(torch.tensor(ids), embed).to(cache.device).repeat(1, 4)
        x, gain = layer.attn_mix.mix(streams)
        proj = project(x, layer.proj)
        core = ops.gdn(proj, layer.conv, layer.decay, layer.bias, layer.gate_norm, cache, 0,
                       Batch(cache, rows), sigmoid_gate=True)
        streams = layer.attn_mix.combine(streams, project(core, layer.out), gain)
        return x, layer.mlp_mix.mix(streams)[0]

    for slot, ids in zip(slots, selected, strict=True):
        for pos in range(0, len(ids) - 5, 256):
            chunk = ids[pos:min(pos + 256, len(ids) - 5)]
            run([(slot, pos, len(chunk), False)], chunk)
    x_gdn, x_moe = run([(slot, len(ids) - 5, 5, True) for slot, ids in zip(slots, selected, strict=True)],
                       [token for ids in selected for token in ids[-5:]])
    scores, ids = F.linear(x_moe, layer.moe.router).float().softmax(-1).topk(8, dim=-1)
    probabilities = (scores / scores.sum(dim=-1, keepdim=True)).bfloat16().float()
    return x_gdn, x_moe, probabilities, ids.int()


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, type=Path)
    cli.add_argument("--inputs", required=True, type=Path)
    cli.add_argument("--continuations", required=True, type=Path, help="32 recorded output token IDs per prompt")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--capture", action="store_true", help="mark the separate Nsight Compute launches")
    a = cli.parse_args()
    tasks = json.loads(a.inputs.read_bytes())
    continuations = json.loads(a.continuations.read_bytes())
    assert len(tasks) == 8 and sum(len(t["ids"]) for t in tasks) == 1124
    assert all(len(continuations[t["key"]]) == 32 for t in tasks)
    torch.set_num_threads(2)
    with ExitStack() as stack:
        reader = Weights(a.model, torch.device("cuda"), stack)
        prefix = "model.language_model."
        layer = Qwen4Layer(reader, prefix + "layers.0.", "linear_attention", 0)
        embed = reader.tensor(prefix + "embed_tokens.weight")
        head = reader.get("lm_head.weight")
        assert head.shape == (248320, 2048)
        bank = layer.moe.experts
        cases = {}
        routing = {}
        for c in (1, 8):
            x, h, prob, ids = inputs(layer, embed, tasks, continuations, c)
            unique = ids.unique().numel()
            expert_bytes = sum(t[0].nbytes for t in (bank.gate_up, bank.down, bank.gate_up_scales, bank.down_scales))
            routing[c] = dict(rows=len(x), assignments=ids.numel(), unique=unique,
                              packed_weight_and_scale_bytes_per_expert=expert_bytes, ids=ids.tolist())
            # Input values do not change cuBLAS dispatch for the dense LM head.
            cases[f"c{c}-head"] = (lambda h=h: project(h, head), head.nbytes)
            cases[f"c{c}-gdn_in"] = (lambda x=x: project(x, layer.proj), layer.proj.nbytes)
            cases[f"c{c}-experts"] = (lambda h=h, p=prob, ids=ids: bank(h, p, ids), unique * expert_bytes)

        # Touch 128 MiB before each measured visit; other layers also intervene
        # between uses of the same weights in the complete model.
        scrub = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
        data = dict(model=a.model.name, routing=routing, visits={}, scrub_bytes=scrub.nbytes)
        for name, (op, weight_bytes) in cases.items():
            for _ in range(3):
                op()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = op()
            durations = []
            for _ in range(15):
                scrub.zero_()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                durations.append(start.elapsed_time(end))
            assert torch.isfinite(output).all().item()
            ms = statistics.median(durations)
            data["visits"][name] = dict(logical_weight_bytes=weight_bytes, median_ms=ms, samples_ms=durations,
                                          logical_weight_GB_s=weight_bytes / (ms * 1e6))
        a.output.write_text(json.dumps(data, indent=2) + "\n")
        if a.capture:
            # The name and order associate each launch with its operator. Pass
            # --kernel-name to restrict replay to GEMMs, excluding cache scrub.
            for name, (op, _) in cases.items():
                scrub.zero_()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                with torch.cuda.nvtx.range(name):
                    op()
                    torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                print(name, time.time_ns(), flush=True)


if __name__ == "__main__":
    main()
