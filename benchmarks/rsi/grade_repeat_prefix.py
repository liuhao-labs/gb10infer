"""Check every greedy prefix shared by repeated reference decodes, independently at each concurrency."""
import json
import sys


def group(waves):
    groups = {}
    for wave in waves:
        for row in wave["rows"]:
            groups.setdefault((wave["c"], row["key"]), []).append(row["ids"])
    return groups


def grade(job):
    reference, actual = group(job["reference"]), group(job["candidate"])
    if not reference or reference.keys() != actual.keys():
        raise ValueError("quality check requires the same prompts at each concurrency")
    by_c = {}
    for (c, key), outputs in reference.items():
        if len(outputs) < 2 or len(actual[c, key]) != len(outputs):
            raise ValueError("repeated trials are required")
        stable = next((i for i, tokens in enumerate(zip(*outputs, strict=True)) if len(set(tokens)) > 1), len(outputs[0]))
        m = by_c.setdefault(c, {"prompts": 0, "covered_prompts": 0, "stable_tokens": 0, "checked_tokens": 0,
                                "matching_tokens": 0, "mismatched_sequences": 0})
        m["prompts"] += 1
        m["covered_prompts"] += int(stable > 0)
        m["stable_tokens"] += stable
        for seq in actual[c, key]:
            count = next((i for i, (a, b) in enumerate(zip(seq[:stable], outputs[0][:stable])) if a != b),
                         min(stable, len(seq)))
            m["checked_tokens"] += stable
            m["matching_tokens"] += count
            m["mismatched_sequences"] += int(count != stable)
    # Require evidence on most prompts in every concurrency level, even for the reference compared with itself.
    passed = all(2 * m["covered_prompts"] > m["prompts"] and m["stable_tokens"] >= m["prompts"]
                 and m["mismatched_sequences"] == 0 for m in by_c.values())
    return {"passed": passed, "metrics": by_c}


if __name__ == "__main__":
    print(json.dumps(grade(json.load(sys.stdin))))
