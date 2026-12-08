"""Trusted streaming evaluator, run in a separate process namespace using the server's loopback interface."""

from concurrent.futures import ThreadPoolExecutor
import json
import re
import statistics
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


URL = "http://127.0.0.1:8000"
HTTP = build_opener(ProxyHandler({}))


def complete(row, cfg, limit):
    body = {"model": cfg["served_name"], "prompt": row["ids"], "temperature": 0, "max_tokens": limit,
            "ignore_eos": True, "return_token_ids": True, "stream": True, "stream_options": {"include_usage": True}}
    req = Request(URL + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    tokens = []
    usage = reason = first = None
    start = time.perf_counter()
    with HTTP.open(req, timeout=cfg["request_seconds"]) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error") or event.get("model") != cfg["served_name"]:
                raise ValueError(f"invalid completion for {row['key']}: {event.get('error')}")
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                if choice["index"] != 0:
                    raise ValueError("expected a single completion")
                ids = choice.get("token_ids") or []
                if any(type(t) is not int or not 0 <= t < cfg["vocab_size"] for t in ids):
                    raise ValueError("invalid output token")
                if ids and first is None:
                    first = time.perf_counter()
                tokens.extend(ids)
                reason = choice.get("finish_reason") or reason
        else:
            raise ValueError("truncated SSE stream")
    end = time.perf_counter()
    if (first is None or not usage or usage["prompt_tokens"] != len(row["ids"]) or
            usage["completion_tokens"] != limit or len(tokens) != limit or reason != "length"):
        raise ValueError(f"token accounting mismatch for {row['key']}, {len(tokens)=}, {usage=}, {reason=}")
    return {"key": row["key"], "ids": tokens, "ttft_ms": 1000 * (first - start), "latency_ms": 1000 * (end - start)}


def draft_count(reference):
    with HTTP.open(URL + "/metrics", timeout=5) as response:
        data = response.read().decode()
    if not reference:
        return int(json.loads(data).get("verified_draft_tokens", 0))
    metric = r'^vllm[:_]spec_decode_num_draft_tokens(?:_total)?(?:\{[^}]*\})?\s+([\d.eE+-]+)'
    return sum(float(v) for v in re.findall(metric, data, re.MULTILINE))


def main():
    job = json.load(sys.stdin)
    cfg, rows = job["config"], job["rows"]
    deadline = time.monotonic() + cfg["startup_seconds"]
    while True:
        try:
            with HTTP.open(URL + "/v1/models", timeout=2) as response:
                models = json.load(response)["data"]
            break
        except (URLError, OSError):
            if time.monotonic() >= deadline:
                raise TimeoutError("model endpoint did not become ready")
            time.sleep(.4)
    if cfg["served_name"] not in (m["id"] for m in models):
        raise ValueError("wrong served model")
    version = None
    if job["reference"]:
        with HTTP.open(URL + "/version", timeout=5) as response:
            version = json.load(response)["version"]
    for c in cfg["concurrencies"]:
        with ThreadPoolExecutor(max_workers=c) as pool:
            list(pool.map(lambda r: complete(r, cfg, min(8, cfg["tokens"])), rows[:c]))
    initial = draft_count(job["reference"]) if cfg["mtp_depth"] else 0
    waves = []
    for index in range(cfg["repeats"]):
        order = cfg["concurrencies"] if index % 2 == 0 else reversed(cfg["concurrencies"])
        for c in order:
            with ThreadPoolExecutor(max_workers=c) as pool:
                started = time.perf_counter()
                outputs = list(pool.map(lambda r: complete(r, cfg, cfg["tokens"]), rows))
                elapsed = time.perf_counter() - started
            n = sum(len(o["ids"]) for o in outputs)
            waves.append({"c": c, "repeat": index, "seconds": elapsed, "tokens": n, "tps": n / elapsed,
                          "median_ttft_ms": statistics.median(o["ttft_ms"] for o in outputs), "rows": outputs})
    verified = draft_count(job["reference"]) - initial if cfg["mtp_depth"] else 0
    if cfg["mtp_depth"] and verified <= 0:
        raise ValueError("no verified speculative tokens during timed workload")
    print(json.dumps({"version": version, "verified_draft_tokens": verified, "waves": waves}))


if __name__ == "__main__":
    main()
