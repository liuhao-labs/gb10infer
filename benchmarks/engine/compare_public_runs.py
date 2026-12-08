"""Compare generated-token throughput and per-request outputs from completed public-task runs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics


def read_run(path):
    record = json.loads(path.read_bytes())
    if not record["completed"]:
        raise ValueError(f"incomplete benchmark: {path}")
    return record


def splits(record):
    cases = defaultdict(list)
    for run in record["runs"]:
        name = f"mixed-c{run['concurrency']}" if run["label"].startswith("mixed-") else run["label"]
        rows = run["rows"]
        if len({r["key"] for r in rows}) != len(rows):
            raise ValueError(f"duplicate request in {run['label']}")
        if name.startswith("mixed-") and {r["key"] for r in rows} != set(record["order"]):
            raise ValueError(f"missing or unexpected request in {run['label']}")
        tokens = sum(len(r["token_ids"]) for r in rows)
        if run["output_budget"] != record["max_output"] or run["summary"]["output_tokens"] != tokens:
            raise ValueError(f"inconsistent output accounting in {run['label']}")
        for r in rows:
            ids, ceiling = r["token_ids"], run["output_budget"]
            if not 0 < len(ids) <= ceiling or len(ids) + r["input_tokens"] > record["max_model_len"]:
                raise ValueError(f"invalid request size: {r['key']}")
            if r["finish_reason"] == "stop" and ids[-1] not in record["eos_token_ids"]:
                raise ValueError(f"missing terminal ID: {r['key']}")
            if r["finish_reason"] == "length" and len(ids) != ceiling:
                raise ValueError(f"incorrect output limit: {r['key']}")
        cases[name].append(run)
    return cases


def output_diffs(left, right):
    outputs = {r["key"]: r["token_ids"] for r in left["rows"]}
    if set(outputs) != {r["key"] for r in right["rows"]}:
        raise ValueError("request sets differ")
    diffs = {}
    for row in right["rows"]:
        a, b = outputs[row["key"]], row["token_ids"]
        if a != b:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            diffs[row["key"]] = {"first_position_zero_based": first, "base_length": len(a), "new_length": len(b)}
    return diffs


def aggregate(runs):
    rows = [row for r in runs for row in r["rows"]]
    wall = sum(r["summary"]["wall_s"] for r in runs)
    tokens = sum(len(r["token_ids"]) for r in rows)
    stop = sum(row["terminal_token"] for row in rows)
    tpot = [r["tpot_s"] for r in rows if r["tpot_s"] is not None]
    counters = Counter()
    for run in runs:
        counters.update(run["counters"])
    accepted = counters["accepted_draft_tokens"] + counters["vllm:spec_decode_num_accepted_tokens"]
    verified = counters["verified_draft_tokens"] + counters["vllm:spec_decode_num_draft_tokens"]
    return {"samples": len(runs), "requests_total": len(rows), "tokens_total": tokens,
            "wall_s_total": wall, "output_tok_s": tokens / wall, "content_tok_s": (tokens - stop) / wall,
            "requests_s": len(rows) / wall, "median_ttft_ms": 1000 * statistics.median(r["ttft_s"] for r in rows),
            "median_tpot_ms": 1000 * statistics.median(tpot) if tpot else None,
            "finish_counts": dict(Counter(r["finish_reason"] for r in rows)), "accepted": accepted,
            "draft_denominator": verified, "acceptance": accepted / verified if verified else None,
            "step_calls": sum(r["step_calls"] for r in runs),
            "output_differences_between_repeats": [output_diffs(runs[0], r) for r in runs[1:]]}


def compare(base, candidate):
    for k in ("model_revision", "input_token_hashes", "order", "eos_token_ids", "max_output",
              "cuda_graph", "kv_cache_gib", "max_model_len", "max_seqs", "token_budget", "chunk_size"):
        if base[k] != candidate[k]:
            raise ValueError(f"benchmark configuration differs: {k}")
    a, b = splits(base), splits(candidate)
    comparison = {}
    for name, runs in b.items():
        if name not in a:
            raise ValueError(f"the baseline has no matching case: {name}")
        x, y = aggregate(a[name]), aggregate(runs)
        diffs = output_diffs(a[name][0], runs[0])
        comparison[name] = {"baseline": x, "candidate": y,
                            "throughput_pct": 100 * (y["output_tok_s"] / x["output_tok_s"] - 1),
                            "request_rate_pct": 100 * (y["requests_s"] / x["requests_s"] - 1),
                            "exact_requests_first_run": len(runs[0]["rows"]) - len(diffs),
                            "requests_first_run": len(runs[0]["rows"]), "token_differences_first_run": diffs}
    return comparison


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(compare(read_run(a.baseline), read_run(a.candidate)), indent=2) + "\n")


if __name__ == "__main__":
    main()
