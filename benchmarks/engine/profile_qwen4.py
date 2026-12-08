"""Time Qwen4 MTP stages and mark steady decode ranges for Nsight Systems."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import resource
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from gb10infer import Engine, SamplingParams, ops, qwen4_ops
from gb10infer.moe import MarlinExperts
from profile_public import runner_events


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def role_ranges(runner, routes):
    # cuBLAS launches can be correlated with these CPU ranges in an eager diagnostic replay.
    weights, banks = {}, {}
    for phase, layers in (("target", runner.layers), ("draft", runner.draft_layers)):
        for index, layer in enumerate(layers):
            kind = "gdn" if layer.kind == "linear_attention" else "attention"
            for name, weight in (("input", layer.proj), ("output", layer.out)):
                weights[weight.data_ptr()] = f"{phase}/{kind}.{name}"
            for mix in (layer.attn_mix, layer.mlp_mix):
                weights[mix.down.data_ptr()] = f"{phase}/hc.down"
                weights[mix.up.data_ptr()] = f"{phase}/hc.up"
            moe = layer.moe
            for name in ("router", "shared_gate", "shared_gate_up", "shared_down"):
                weights[getattr(moe, name).data_ptr()] = f"{phase}/{name}"
            banks[id(moe.experts)] = phase, index
    for phase, mix in (("target", runner.target_mix), ("draft", runner.draft_mix)):
        weights[mix.down.data_ptr()] = f"{phase}/final_hc.down"
        weights[mix.up.data_ptr()] = f"{phase}/final_hc.up"
    weights[runner.ple.proj.data_ptr()] = "target/ple"
    weights[runner.fc_embed.data_ptr()] = "draft/fc_embed"
    weights[runner.fc_hidden.data_ptr()] = "draft/fc_hidden"
    head_ptr = runner.head.data_ptr()
    linear, experts = F.linear, MarlinExperts.__call__

    def marked_linear(x, weight, bias=None):
        address = weight.data_ptr()
        if address == head_ptr:
            role = "target/vocab" if len(weight) == len(runner.head) else "draft/vocab_prefix"
        else:
            role = weights.get(address, "other")
        with torch.cuda.nvtx.range("linear/" + role):
            return linear(x, weight, bias)

    def marked_experts(bank, x, probabilities, ids):
        phase, index = banks[id(bank)]
        routes.append((phase, index, ids.detach()))
        with torch.cuda.nvtx.range("routed/" + phase):
            return experts(bank, x, probabilities, ids)

    with patch.object(F, "linear", marked_linear), patch.object(MarlinExperts, "__call__", marked_experts):
        yield


def decode(engine, tasks, label, steps, mode):
    request = SamplingParams(max_new_tokens=256, ignore_eos=True)
    rids = [engine.add_request(t["ids"], request) for t in tasks]
    outputs = {rid: [] for rid in rids}
    def advance():
        for event in engine.step():
            outputs[event.request_id].extend(event.token_ids)
    try:
        while min(map(len, outputs.values())) < 64:
            advance()
        prefix = [len(v) for v in outputs.values()]
        torch.cuda.synchronize()
        begin = engine.metrics.copy()
        runner = engine.runner
        forward, lookup = runner.forward, runner.ple.table.lookup
        dispatch, calls, routes = Counter(), [], []

        def with_dispatch(ids, batch, previous=None):
            key = (previous is not None, batch.size, batch.uniform, batch.has_trials, batch.splits)
            hit = key in runner.graphs
            value = forward(ids, batch, previous)
            graph = runner.graph_mode and not batch.qsa_history and key in runner.graphs
            kind = ("replay" if hit else "capture") if graph else "eager"
            dispatch[("target" if previous is None else "draft", kind)] += 1
            return value

        def with_lookup(*args):
            usage = resource.getrusage(resource.RUSAGE_THREAD)
            start = time.perf_counter_ns()
            value = lookup(*args)
            duration = (time.perf_counter_ns() - start) / 1e6
            end = resource.getrusage(resource.RUSAGE_THREAD)
            calls.append((duration, end.ru_majflt-usage.ru_majflt, end.ru_minflt-usage.ru_minflt))
            return value

        traced = mode in ("trace", "roles")
        with ExitStack() as stack:
            if mode == "roles":
                stack.enter_context(patch.object(runner, "graph_mode", False))
                stack.enter_context(role_ranges(runner, routes))
            if mode != "plain":
                stack.enter_context(patch.object(runner, "forward", with_dispatch))
                stack.enter_context(patch.object(runner.ple.table, "lookup", with_lookup))
            events = stack.enter_context(runner_events(runner)) if mode != "plain" else {}
            if traced:
                torch.cuda.cudart().cudaProfilerStart()
            try:
                with torch.cuda.nvtx.range("generation/" + label) if traced else nullcontext():
                    start_cpu, start = time.thread_time_ns(), time.perf_counter_ns()
                    for _ in range(steps):
                        assert len(engine.active) == len(tasks)
                        advance()
                    torch.cuda.synchronize()
                    wall_ms = (time.perf_counter_ns() - start) / 1e6
                    cpu_ms = (time.thread_time_ns() - start_cpu) / 1e6
            finally:
                if traced:
                    torch.cuda.cudart().cudaProfilerStop()
        stats = {name: dict(count=len(pairs), ms=sum(a.elapsed_time(b) for a, b in pairs)) for name, pairs in events.items()}
        result = dict(label=label, mode=mode, prefix=prefix, steps=steps, wall_ms=wall_ms, thread_cpu_ms=cpu_ms,
                      counts=dict(engine.metrics-begin), keys=[t["key"] for t in tasks],
                      hashes=[digest(ids) for ids in outputs.values()], stage=stats,
                      lookup_ms=sum(t for t, _, _ in calls), major_faults=sum(maj for _, maj, _ in calls),
                      minor_faults=sum(mi for _, _, mi in calls), graph_calls={"/".join(k): v for k, v in dispatch.items()},
                      routes=[dict(phase=p, layer=i, rows=len(ids), assignments=ids.numel(), unique=ids.unique().numel())
                              for p, i, ids in routes])
        assert result["counts"]["target_steps"] == steps and result["counts"].get("prefill_tokens", 0) == 0
        return result
    finally:
        for rid in rids:
            engine.cancel(rid)


def long_prefill(engine, task, instrument):
    params = SamplingParams(max_new_tokens=64, ignore_eos=True)
    rid = engine.add_request(task["ids"], params)
    events, chunks = [], []
    def timed(fn, name):
        def call(*args, **kwargs):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            value = fn(*args, **kwargs)
            b.record()
            events.append((name, a, b))
            return value
        return call
    try:
        with ExitStack() as stack:
            if instrument:
                sparse = qwen4_ops.SparseAttention
                stack.enter_context(patch.object(sparse, "__call__", timed(sparse.__call__, "attention")))
                stack.enter_context(patch.object(qwen4_ops, "_indexed_context", timed(qwen4_ops._indexed_context, "indexed_context")))
                stack.enter_context(patch.object(ops, "gdn", timed(ops.gdn, "gdn")))
            t0 = time.perf_counter_ns()
            while True:
                m = engine.metrics.copy()
                start = time.perf_counter_ns()
                first = [t for event in engine.step() for t in event.token_ids]
                torch.cuda.synchronize()
                end = time.perf_counter_ns()
                chunks.append(dict(rows=engine.metrics["prefill_tokens"]-m["prefill_tokens"],
                                   ms=(end-start)/1e6, pairs=events[:]))
                events.clear()
                if first:
                    ttft = (end-t0)/1e6
                    break
        for chunk in chunks:
            data = Counter()
            for name, a, b in chunk.pop("pairs"):
                data[name] += a.elapsed_time(b)
            chunk["stage_ms"] = dict(data)
        assert sum(c["rows"] for c in chunks) == len(task["ids"])
        return dict(instrument=instrument, ttft_ms=ttft, first=first, chunks=chunks)
    finally:
        engine.cancel(rid)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--long-input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--capture", action="store_true", help="add two normal graph and two eager annotation capture ranges")
    args = p.parse_args()
    tasks = json.loads(args.inputs.read_bytes())
    assert 1 <= args.steps <= 16 and len(tasks) == 8 and sum(len(t["ids"]) for t in tasks) == 1124
    engine = Engine(args.model, max_model_len=47648, max_seqs=8, token_budget=512, chunk_size=256,
                    cache_pages=2978, mtp_depth=4)
    report = dict(checkpoint=args.model.name, steps=args.steps, cases=[], long=[])
    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=1) + "\n")
        tmp.replace(args.output)
    def run(batch, label, n, mode):
        row = decode(engine, batch, label, n, mode)
        report["cases"].append(row)
        save()
        print(label, mode, round(row["wall_ms"]/n, 2), flush=True)
        return row
    try:
        warm = SamplingParams(max_new_tokens=24, ignore_eos=True)
        for task in tasks:
            engine.generate([task["ids"]], warm)
        engine.generate([t["ids"] for t in tasks], warm)
        # First visit initializes remaining graph shapes. Subsequent modes follow
        # identical absolute positions; graph hits and eager fallbacks are counted.
        cases = [(f"c1-{i+1}", [task]) for i, task in enumerate(tasks)] + [("c8", tasks)]
        reference = {name: run(batch, name, args.steps, "warm")["hashes"] for name, batch in cases}
        for order in (cases, list(reversed(cases))):
            for name, batch in order:
                for mode in ("plain", "events"):
                    result = run(batch, name, args.steps, mode)
                    assert result["hashes"] == reference[name], (name, mode, "replay differs")
        if args.capture:
            for mode in ("trace", "roles"):
                for name, batch in (cases[0], cases[-1]):
                    n = args.steps if mode == "trace" else 2
                    result = run(batch, name+"-"+mode, n, mode)
                    if mode == "trace":
                        assert result["hashes"] == reference[name]
        if args.long_input:
            task = json.loads(args.long_input.read_bytes())
            assert len(task["ids"]) == 4111
            for mode in (False, False, True, False):
                report["long"].append(long_prefill(engine, task, mode))
                save()
            assert len({tuple(r["first"]) for r in report["long"]}) == 1
        report["complete"] = True
        save()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
