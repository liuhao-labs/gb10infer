"""Compare TensorFold and gb10infer over HTTP on the eight pinned ShareGPT prompts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from threading import Barrier
import time
from urllib.request import ProxyHandler, Request, build_opener

from bench_public import digest, summary
from prepare_sharegpt import MANIFEST, QUICK_COUNT


def complete(url, model, task, limit, drafts, fixed, eos):
    payload = {"model": model, "prompt": task["ids"], "max_tokens": limit, "temperature": 0,
               "ignore_eos": fixed}
    if drafts is not None:
        payload.update(return_token_ids=True, draft=drafts)
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}))
    start = time.perf_counter()
    with opener.open(request, timeout=240) as response:
        result = json.load(response)
    latency = time.perf_counter() - start
    usage, choice = result["usage"], result["choices"][0]
    count, reason = usage["completion_tokens"], choice["finish_reason"]
    prompt_len = len(task["ids"])
    if (usage["prompt_tokens"] != prompt_len or not 0 < count <= limit
            or reason not in ("stop", "length") or (reason == "length" and count != limit)
            or (fixed and reason != "length")):
        raise ValueError(f"unexpected usage or finish reason for {task['key']}: {usage}, {reason}")
    row = {"key": task["key"], "workload": task["workload"], "input_tokens": prompt_len, "output_tokens": count,
           "finish_reason": reason, "latency_s": latency}
    if drafts is None:
        row["text_sha256"] = hashlib.sha256(choice["text"].encode()).hexdigest()
        return row
    runtime = result["tensorfold"]
    tokens = runtime["token_ids"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if (len(tokens) != count or cached or runtime["sampling"] != "greedy" or runtime["drafts"] != drafts
            or (reason == "stop" and tokens[-1] not in eos)):
        raise ValueError(f"unexpected token IDs, cache or decode settings for {task['key']}")
    fingerprint = hashlib.sha256(",".join(map(str, tokens)).encode()).hexdigest()
    if fingerprint != runtime["token_sha256"]:
        raise ValueError(f"token IDs differ from the server's fingerprint for {task['key']}")
    return {**row, "cached_tokens": cached, "token_ids": tokens, "terminal_token": not fixed and tokens[-1] in eos,
            "ttft_s": runtime["time_to_first_token"],
            "tpot_s": runtime["seconds"] / (len(tokens) - 1) if len(tokens) > 1 else None,
            "prefill_s": runtime["prefill_seconds"], "decode_tok_s": runtime["tokens_per_second"],
            "speculative": result["speculative"]}


def wave(tasks, concurrency, call):
    if concurrency not in (1, len(tasks)):
        raise ValueError("expected sequential requests or one simultaneous wave")
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        if concurrency == 1:
            start = time.perf_counter()
            rows = list(pool.map(call, tasks))
        else:
            barrier = Barrier(len(tasks) + 1)

            def submit(task):
                barrier.wait(timeout=30)
                return call(task)

            futures = [pool.submit(submit, task) for task in tasks]
            start = time.perf_counter()
            barrier.wait(timeout=30)
            rows = [future.result() for future in futures]
        elapsed = time.perf_counter() - start
    return rows, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="JSON list from bench_public.prepare_tasks")
    parser.add_argument("--url", default="http://127.0.0.1:18091/v1/completions")
    parser.add_argument("--model", help="served model name (default: q9 for TensorFold and Qwen/Qwen3.5-9B for gb10infer)")
    parser.add_argument("--mode", choices=("plain", "mtp", "mtp4", "dflash-tree", "dflash-chain", "native-w4a16"),
                        required=True, help="select the configuration already loaded by the server")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_bytes())
    tasks = json.loads(args.inputs.read_bytes())
    for row, task in zip(manifest["tasks"][:QUICK_COUNT], tasks, strict=True):
        if (task["key"] != f"{row['source']}/{row['id']}" or len(task["ids"]) != row["input_tokens"]
                or digest(task["ids"]) != row["input_ids_sha256"]):
            raise ValueError(f"expected the pinned input IDs for {row['id']}")

    native = args.mode == "native-w4a16"
    drafts = None if native else args.mode != "plain"
    model = args.model or (manifest["tokenization"]["model"] if native else "q9")
    eos = (248044, 248046)
    report = {"engine": "gb10infer" if native else "tensorfold", "mode": args.mode,
              "model_revision": manifest["tokenization"]["revision"],
              "eos_token_ids": eos, "input_token_hashes": {t["key"]: digest(t["ids"]) for t in tasks},
              "order": [t["key"] for t in tasks], "completed": False, "runs": []}

    def save():
        partial = args.output.with_suffix(".partial")
        partial.write_text(json.dumps(report, indent=2) + "\n")
        partial.replace(args.output)

    ordered = sorted(tasks, key=lambda task: len(task["ids"]))

    def warmup(task):
        return complete(args.url, model, task, 16, drafts, True, eos)

    wave([ordered[0], ordered[-1]], 1, warmup)
    wave(ordered, len(tasks), warmup)
    for limit, fixed, sweeps in ((256, True, (8, 1, 8)), (1024, False, (8, 8))):
        def generate(task):
            return complete(args.url, model, task, limit, drafts, fixed, eos)

        for concurrency in sweeps:
            rows, elapsed = wave(tasks, concurrency, generate)
            totals = None
            if native:
                tokens = sum(row["output_tokens"] for row in rows)
                result = {"requests": len(rows), "output_tokens": tokens, "wall_s": elapsed, "output_tok_s": tokens / elapsed}
            else:
                totals = {key: sum(row["speculative"][key] for row in rows) for key in ("rounds", "drafted", "accepted")}
                if (totals["drafted"] > 0) != drafts:
                    raise ValueError(f"unexpected draft activity for {args.mode}")
                result = summary(rows, elapsed)
            report["runs"].append({"output_budget": limit, "ignore_eos": fixed, "concurrency": concurrency,
                                   "summary": result, "drafts": totals, "rows": rows})
            save()
            print(f"{args.mode} c{concurrency} {limit}: {result['output_tokens']} tokens, "
                  f"{elapsed:.3f} s, {result['output_tok_s']:.2f} t/s, {totals}", flush=True)
    report["completed"] = True
    save()


if __name__ == "__main__":
    main()
