"""Compare a candidate with a frozen workload. Use --gate for RSI promotion."""

import argparse
import json
import statistics
from pathlib import Path


def compare(base, candidate):
    if base["model_revision"] != candidate["model_revision"]:
        raise ValueError("different model revisions")
    suites = ("counting_control", "held_out")
    if any((name in base) != (name in candidate) for name in suites):
        raise ValueError("workload suites differ")
    results = []
    for name in ("mixed", *suites):
        if name != "mixed" and name not in base:
            continue
        a, b = (x if name == "mixed" else x[name] for x in (base, candidate))
        if a["prompts"] != b["prompts"] or a["cases"].keys() != b["cases"].keys():
            raise ValueError("requests or batch sizes differ")
        for batch, left in a["cases"].items():
            right = b["cases"][batch]
            if ([len(ids) for ids in left["token_ids"]] != [len(ids) for ids in right["token_ids"]]
                    or len(left["token_ids"]) != int(batch)):
                raise ValueError("output token counts differ")
            differences = []
            for i, (x, y) in enumerate(zip(left["token_ids"], right["token_ids"])):
                if x != y:
                    pos = next(j for j, (u, v) in enumerate(zip(x, y)) if u != v)
                    differences.append({"request": i, "position": pos, "baseline": x[pos], "candidate": y[pos]})
            tokens = sum(map(len, left["token_ids"]))
            l = tokens / statistics.median(left["seconds"])
            r = tokens / statistics.median(right["seconds"])
            results.append({"workload": name, "batch": int(batch), "baseline_tok_s": l, "candidate_tok_s": r,
                            "ratio": r / l, "first_differences": differences, "repeatable": not (
                                left.get("different_rounds") or right.get("different_rounds"))})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--min-ratio", type=float, default=1.)
    args = parser.parse_args()
    rows = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    print(json.dumps(rows, indent=2))
    if args.gate and any(r["first_differences"] or not r["repeatable"] or r["ratio"] < args.min_ratio for r in rows):
        raise SystemExit(1)
