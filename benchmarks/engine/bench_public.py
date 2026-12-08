"""Run the pinned public prompts with natural EOS and refill each free request slot."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from bench_config import (add_engine_args, add_nvfp4_args, close_engine, cuda_allocator_snapshot,
                          engine_counters, load_engine)
from prepare_public_tasks import MANIFEST
from prepare_sharegpt import DEFAULT_TASKS, LONG_MANIFEST, MANIFEST as SHAREGPT_MANIFEST, QUICK_COUNT


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def select_tasks(path, num_prompts=None):
    rows = [json.loads(x) for x in path.read_bytes().splitlines()]
    sharegpt = bool(rows) and rows[0].get("source") == "sharegpt"
    manifest_path = SHAREGPT_MANIFEST if sharegpt else MANIFEST
    if sharegpt and rows[0].get("workload") == "sharegpt-long":
        manifest_path = LONG_MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    frozen = manifest["tasks"]
    if len(rows) != len(frozen):
        raise ValueError("unexpected task count")
    default_count = min(QUICK_COUNT, len(frozen)) if sharegpt else len(frozen)
    count = default_count if num_prompts is None else num_prompts
    if not 1 <= count <= len(frozen):
        raise ValueError(f"--num-prompts must be between 1 and {len(frozen)}")
    for row, expected in zip(rows, frozen, strict=True):
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"task manifest differs at {expected}")
        fmt = manifest["sources"][row["source"]]["format"]
        prompt = row["prompt"]
        if row["format"] != fmt or hashlib.sha256(prompt.encode()).hexdigest() != expected["input_sha256"]:
            raise ValueError(f"input text or format differs at {expected}")
    if not sharegpt:
        buckets = defaultdict(list)
        for row in rows:
            buckets[row["workload"]].append(row)
        rng = random.Random(20261201)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        # Keep the historical order: one prompt from each category in every wave.
        rows = [row for wave in zip(*buckets.values(), strict=True) for row in wave]
    return rows[:count], len(frozen)


def tokenize_tasks(rows, model):
    from gb10infer.tokenization import Qwen4Tokenizer, load_tokenizer
    tokenizer = load_tokenizer(model)
    qwen4 = isinstance(tokenizer, Qwen4Tokenizer)
    tasks, by_workload = [], defaultdict(list)
    for row in rows:
        prompt = row["prompt"]
        if row["format"] == "chat":
            ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                                return_dict=False, add_generation_prompt=True, enable_thinking=False)
        else:
            ids = tokenizer.encode(prompt, add_special_tokens=False)
        key = f"{row['source']}/{row['id']}"
        # The historical token counts and digests belong to Qwen3.5's tokenizer.
        if not qwen4 and len(ids) != row["input_tokens"]:
            raise ValueError(f"token count changed for {key}")
        if not qwen4 and row["source"] == "sharegpt" and digest(ids) != row["input_ids_sha256"]:
            raise ValueError(f"Qwen token IDs changed for {key}")
        task = {"key": key, "workload": row["workload"], "ids": ids}
        tasks.append(task)
        by_workload[row["workload"]].append(task)
    return tasks, by_workload, tokenizer.eos_token_id


def prepare_tasks(path, model):
    rows, _ = select_tasks(path)
    return tokenize_tasks(rows, model)


def summary(rows, seconds):
    tokens = sum(len(row["token_ids"]) for row in rows)
    text_tokens = tokens - sum(row["terminal_token"] for row in rows)
    tpot = [row["tpot_s"] for row in rows if row["tpot_s"] is not None]
    return {"requests": len(rows), "output_tokens": tokens, "content_tokens": text_tokens,
            "wall_s": seconds, "output_tok_s": tokens / seconds, "content_tok_s": text_tokens / seconds,
            "requests_s": len(rows) / seconds, "median_ttft_s": statistics.median(row["ttft_s"] for row in rows),
            "median_tpot_s": statistics.median(tpot) if tpot else None,
            "finish": dict(Counter(row["finish_reason"] for row in rows))}


def make_interface(engine, args, eos):
    if args.engine == "native":
        from gb10infer import SamplingParams
        def params(limit):
            return SamplingParams(max_new_tokens=limit, temperature=0, ignore_eos=False, stop_token_ids=tuple(eos))
        def submit(ids, sampling, external_id):
            return engine.add_request(ids, sampling)
        def step():
            return [(x.request_id, x.token_ids, x.finish_reason) for x in engine.step()]
    else:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        core = engine.llm_engine
        def params(limit):
            return SamplingParams(max_tokens=limit, temperature=0, ignore_eos=False, stop_token_ids=eos,
                                  detokenize=False, output_kind=RequestOutputKind.DELTA)
        def submit(ids, sampling, external_id):
            core.add_request(external_id, {"prompt_token_ids": ids}, sampling)
            return external_id
        def step():
            return [(x.request_id, x.outputs[0].token_ids, x.outputs[0].finish_reason) for x in core.step()]
    return submit, step, params


def run(engine, args, interface, tasks, concurrency, limit, label, eos, *, progress=False, time_to_token=None):
    import torch
    submit, step, params = interface
    sampling = params(limit)
    active, completed = {}, []
    next_task = step_calls = 0
    before = engine_counters(engine, args.engine)
    previous_request = before
    previous_step = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    while len(completed) < len(tasks):
        while len(active) < concurrency and next_task < len(tasks):
            t = tasks[next_task]
            row = {"key": t["key"], "workload": t["workload"], "input_tokens": len(t["ids"]),
                   "admitted_at": time.perf_counter(), "first_at": None, "last_at": None, "token_ids": []}
            rid = submit(t["ids"], sampling, f"{label}-{next_task}")
            active[rid] = row
            next_task += 1
        events = step()
        now = time.perf_counter()
        step_calls += 1
        for rid, ids, reason in events:
            row = active[rid]
            if ids:
                if row["first_at"] is None:
                    row["first_at"] = now
                row["last_at"] = now
                if time_to_token is not None and len(row["token_ids"]) < time_to_token <= len(row["token_ids"]) + len(ids):
                    row["time_to_token_s"] = now - row["admitted_at"]
                row["token_ids"].extend(ids)
            if reason is None:
                continue
            n = len(row["token_ids"])
            if reason not in ("length", "stop") or not 0 < n <= limit or (reason == "length" and n != limit):
                raise ValueError(f"invalid completion at {row['key']}: {reason}, {n} tokens")
            terminal = row["token_ids"][-1] in eos
            if reason == "stop" and not terminal:
                raise ValueError(f"{row['key']}: engine omitted the configured stop ID")
            first, last, admitted = row.pop("first_at"), row.pop("last_at"), row.pop("admitted_at")
            row.update(finish_reason=reason, terminal_token=terminal, ttft_s=first - admitted,
                       latency_s=now - admitted, tpot_s=(last - first) / (n - 1) if n > 1 else None)
            if concurrency == 1:
                row["step_calls"] = step_calls - previous_step
                previous_step = step_calls
                if args.engine == "native":
                    current = engine_counters(engine, args.engine)
                    row["counters"] = {k: v - previous_request.get(k, 0) for k, v in current.items()}
                    previous_request = current
            completed.append(active.pop(rid))
            if progress and len(completed) % 16 == 0:
                print(f"{label} {len(completed)}/{len(tasks)}", flush=True)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    counters = engine_counters(engine, args.engine)
    return {"label": label, "concurrency": concurrency, "step_calls": step_calls, "output_budget": limit,
            "summary": summary(completed, seconds), "counters": {k: v - before.get(k, 0) for k, v in counters.items()},
            "rows": completed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_engine_args(p, default_kv_gib=12, default_mtp=4)
    add_nvfp4_args(p)
    p.add_argument("--mlp-input-scales", type=Path, help="use calibrated per-projection global scales with native W4A4")
    p.add_argument("--measure-cuda-memory", action="store_true",
                   help="record worker-side PyTorch CUDA allocated and reserved bytes around each measured sweep")
    p.add_argument("--tasks", type=Path, default=DEFAULT_TASKS, help="prepared daily or long ShareGPT, or historical public64 JSONL")
    p.add_argument("--num-prompts", type=int,
                   help=f"take this many requests in frozen order (daily ShareGPT defaults to {QUICK_COUNT}, long inputs to all five)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-output", type=int, default=1024)
    p.add_argument("--sweeps", nargs="+", type=int, help="concurrencies to replay (ShareGPT default 1)")
    p.add_argument("--by-workload", action="store_true", help="also time each category alone with eight slots")
    args = p.parse_args()
    if args.mlp_nvfp4 and (args.engine != "native" or args.fp8 != "off"):
        p.error("--mlp-nvfp4 requires the native engine with --fp8 off")
    if args.mlp_input_scales and args.mlp_nvfp4 != "w4a4":
        p.error("--mlp-input-scales requires --mlp-nvfp4 w4a4")
    if not args.tasks.is_file():
        p.error(f"missing task file {args.tasks}; generate it with prepare_sharegpt.py or pass --tasks")
    try:
        rows, corpus_size = select_tasks(args.tasks, args.num_prompts)
    except ValueError as error:
        p.error(str(error))
    tasks, groups, tokenizer_eos = tokenize_tasks(rows, args.model)
    sharegpt = rows[0]["source"] == "sharegpt"
    long_inputs = "sharegpt-long" in groups
    if args.sweeps is None:
        args.sweeps = [1] if sharegpt else [8, 1, 8]
    if args.max_output <= 0 or any(not 1 <= c <= args.max_seqs for c in args.sweeps):
        p.error("output budget must be positive and concurrency must be within --max-seqs")
    if args.by_workload and (args.max_seqs < 8 or any(len(group) < 8 for group in groups.values())):
        p.error("--by-workload requires eight sequence slots and at least eight requests per workload")
    if max(args.sweeps) > len(tasks):
        p.error(f"only {len(tasks)} distinct requests are available for a concurrency sweep")
    required = max(len(t["ids"]) for t in tasks) + args.max_output
    if args.max_model_len is not None and args.max_model_len < required:
        p.error(f"complete prompts plus their output budget require at least {required} context tokens")
    checkpoint = json.loads((args.model / "config.json").read_bytes())
    config = checkpoint["text_config"]
    generation_path = args.model / "generation_config.json"
    generation = json.loads(generation_path.read_bytes()) if generation_path.exists() else {}
    eos = set()
    for value in (config["eos_token_id"], generation.get("eos_token_id", [])):
        eos.update(value if isinstance(value, list) else [value])
    if tokenizer_eos is not None:
        eos.add(tokenizer_eos)
    eos = sorted(eos)

    start = time.perf_counter()
    scales = None
    if args.mlp_input_scales:
        from calibrate_mlp_nvfp4 import read_input_scales
        scales = read_input_scales(args.mlp_input_scales, args.model.name)
    engine, capacity = load_engine(args, mlp_nvfp4=args.mlp_nvfp4, mlp_input_scales=scales,
                                   mtp_w4a16=args.mtp_w4a16, gdn_input_w4a16=args.gdn_input_w4a16)
    load_s = time.perf_counter() - start
    report = {"engine": args.engine, "model_revision": args.model.name, "model_capacity": config["max_position_embeddings"],
              "dataset": rows[0]["workload"] if sharegpt else "public64", "num_prompts": len(tasks), "corpus_size": corpus_size,
              "max_model_len_requested": args.max_model_len, "max_model_len": capacity, "kv_cache_gib": args.kv_cache_gib,
              "max_required_context": required, "max_output": args.max_output, "eos_token_ids": eos,
              "mtp": args.mtp, "fp8": args.fp8, "draft_vocab_prefix": args.draft_vocab_prefix,
              "adaptive_mtp": args.adaptive_mtp, "defer_gdn": args.defer_gdn, "cuda_graph": not args.eager,
              "mtp_w4a16": args.mtp_w4a16, "gdn_input_w4a16": args.gdn_input_w4a16,
              "qwen4_gdn_input": args.qwen4_gdn_input,
              "suffix_draft_tokens": args.suffix_draft_tokens,
              "max_seqs": args.max_seqs, "token_budget": 512, "chunk_size": 256, "load_s": load_s,
              "input_token_hashes": {t["key"]: digest(t["ids"]) for t in tasks},
              "order": [t["key"] for t in tasks], "completed": False, "runs": []}

    if config["model_type"] in ("qwen3_5_moe_text", "qwen4_moe_text"):
        report["checkpoint_quantization"] = checkpoint.get("quantization_config")
        report["routed_experts_per_token"] = config["num_experts_per_tok"]

    def save():
        temp = args.output.with_suffix(".partial")
        temp.write_text(json.dumps(report, separators=(",", ":")) + "\n")
        temp.replace(args.output)

    try:
        checkpoint_info = args.model / "gb10_mlp_nvfp4.json"
        if args.engine == "vllm" and checkpoint_info.is_file():
            from vllm_mlp_audit import inspect_mlp_worker
            metadata = json.loads(checkpoint_info.read_bytes())
            mode = metadata["mode"]
            report["target_mlp_nvfp4"] = mode
            report["checkpoint_export"] = metadata
            report["vllm_mlp_audit"], = engine.collective_rpc(inspect_mlp_worker, args=(mode, bool(args.mtp)))
            print(report["vllm_mlp_audit"], flush=True)
        if args.mlp_nvfp4:
            if args.mlp_input_scales:
                report["calibration_sha256"] = hashlib.sha256(args.mlp_input_scales.read_bytes()).hexdigest()
            report["target_mlp_nvfp4"] = args.mlp_nvfp4
        if long_inputs:
            report["time_to_token"] = 64
        if capacity < required:
            raise ValueError(f"resolved context {capacity} cannot admit this workload ({required})")
        if args.engine == "native":
            report["kv_pages"] = engine.cache.page_count
            report["kv_pool_bytes"] = sum(t.numel() * t.element_size() for t in (engine.cache.k, engine.cache.v))
        save()
        print(f"Resolved context {capacity}, model {report['model_capacity']}, required {required}", flush=True)
        api = make_interface(engine, args, eos)
        warm_limit = min(16, args.max_output)
        if sharegpt:
            ordered = sorted(tasks, key=lambda t: len(t["ids"]))
            for c in sorted(set(args.sweeps)):
                n = len(tasks) if long_inputs else min(len(tasks), max(c, 2))
                warm = [ordered[i * (len(ordered) - 1) // max(1, n - 1)] for i in range(n)]
                run(engine, args, api, warm, c, warm_limit, f"warm-{c}", eos)
        else:
            # Preserve the historical mixed-workload warmup and order.
            warm = [min(group, key=lambda t: len(t["ids"])) for group in groups.values()]
            warm += [max(tasks, key=lambda t: len(t["ids"]))]
            run(engine, args, api, warm, min(8, args.max_seqs), warm_limit, "warm-mixed", eos)
            run(engine, args, api, [warm[0], warm[-1]], 1, warm_limit, "warm-1", eos)
            for concurrency in sorted({c for c in args.sweeps if c > 8}):
                run(engine, args, api, tasks[:concurrency], concurrency, warm_limit, f"warm-{concurrency}", eos)
        plan = [(f"mixed-c{c}-{i}", tasks, c) for i, c in enumerate(args.sweeps)]
        if args.by_workload:
            plan += [(f"group-{name}", group, 8) for name, group in groups.items()]
        for label, job, concurrency in plan:
            if args.measure_cuda_memory:
                before = cuda_allocator_snapshot(engine, args.engine, reset_peaks=True)
            result = run(engine, args, api, job, concurrency, args.max_output, label, eos,
                         progress=len(job) > 8, time_to_token=report.get("time_to_token"))
            if args.measure_cuda_memory:
                result["cuda_allocator"] = {"before": before, "after": cuda_allocator_snapshot(engine, args.engine)}
            report["runs"].append(result)
            save()
            print(label, result["summary"], flush=True)
        report["completed"] = True
        save()
    finally:
        close_engine(engine, args.engine)


if __name__ == "__main__":
    main()
