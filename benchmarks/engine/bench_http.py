"""Exercise an OpenAI completion endpoint with the offline benchmark's token IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
from urllib.request import ProxyHandler, Request, build_opener


def p95(values):
    ordered = sorted(values)
    return ordered[(95 * len(ordered) + 99) // 100 - 1] if ordered else None


def request(url, model, prompt, limit):
    payload = {"model": model, "prompt": prompt, "max_tokens": limit, "temperature": 0,
               "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    req = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}))
    pieces, arrivals, usage = [], [], None
    done = False
    start = time.perf_counter()
    with opener.open(req, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            item = json.loads(value)
            if item.get("error"):
                raise RuntimeError(item["error"])
            usage = item.get("usage") or usage
            if item.get("choices"):
                piece = item["choices"][0].get("text", "")
                if piece:
                    arrivals.append(time.perf_counter() - start)
                    pieces.append(piece)
    if not done or not arrivals or usage is None or usage["completion_tokens"] != limit:
        raise RuntimeError("incomplete HTTP completion or usage")
    return {"output_tokens": usage["completion_tokens"], "prompt_tokens": usage["prompt_tokens"],
            "ttft_s": arrivals[0], "ttft_plus_decode_s": arrivals[-1],
            "tpot_s": (arrivals[-1] - arrivals[0]) / (limit - 1),
            "event_gaps_s": [b - a for a, b in zip(arrivals, arrivals[1:])],
            "duration_s": time.perf_counter() - start, "text": "".join(pieces)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--waves", type=int, default=5)
    parser.add_argument("--suite", choices=("mixed", "counting_control"), default="counting_control")
    args = parser.parse_args()
    if args.tokens < 2 or args.waves < 1:
        parser.error("expected at least two output tokens and one wave")
    workload = json.loads(args.workload.read_text())
    prompts = (workload if args.suite == "mixed" else workload[args.suite])["prompts"]
    if len(prompts) < 8:
        parser.error("expected eight tokenized prompts")
    url = args.base_url.rstrip("/") + "/v1/completions"
    cases = {}
    for concurrency in (1, 8):
        def run(prompt):
            return request(url, args.model, prompt, args.tokens)

        inputs = prompts[:concurrency]
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(run, inputs))
            started = time.perf_counter()
            rows = list(pool.map(run, inputs * args.waves))
            elapsed = time.perf_counter() - started
        cases[concurrency] = {
            "seconds": elapsed, "requests": len(rows), "output_tok_s": sum(r["output_tokens"] for r in rows) / elapsed,
            "median_ttft_s": statistics.median(r["ttft_s"] for r in rows), "p95_ttft_s": p95([r["ttft_s"] for r in rows]),
            "median_tpot_s": statistics.median(r["tpot_s"] for r in rows),
            "p95_event_gap_s": p95([t for row in rows for t in row["event_gaps_s"]]), "records": rows,
        }
        print(concurrency, {k: v for k, v in cases[concurrency].items() if k != "records"}, flush=True)
    args.output.write_text(json.dumps({"suite": args.suite, "model_revision": workload["model_revision"],
                                      "prompts": prompts, "output_limit": args.tokens, "cases": cases}, indent=2) + "\n")


if __name__ == "__main__":
    main()
