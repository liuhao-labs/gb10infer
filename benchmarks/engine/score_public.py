"""Score the eight math and eight news answers after generation, outside the timed window."""

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import statistics


def final_number(text):
    # GSM8K-style responses commonly finish with either a boxed number or a bold number.
    numbers = re.findall(r"(?<![\w])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)
    if numbers:
        try:
            return Decimal(numbers[-1].replace(",", ""))
        except InvalidOperation:
            return None
    return None


def rouge_l(candidate, reference):
    """ROUGE-L F1 with lowercase English alphanumeric tokens and no stemming."""
    pred = re.findall(r"[a-z0-9]+", candidate.lower())
    ref = re.findall(r"[a-z0-9]+", reference.lower())
    if not pred or not ref:
        return 0.
    previous = [0] * (len(ref) + 1)
    for word in pred:
        current = [0]
        for i, target in enumerate(ref, 1):
            current.append(previous[i - 1] + 1 if word == target else max(previous[i], current[-1]))
        previous = current
    return 2 * previous[-1] / (len(pred) + len(ref))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", required=True, type=Path, help="prepare_public_tasks.py --with-references output")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--concurrency", type=int, default=8, help="score the first mixed sweep at this concurrency")
    p.add_argument("--code-cases", type=Path, help="export decoded HumanEval candidates for separate test execution")
    p.add_argument("runs", nargs="+", type=Path)
    a = p.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    tasks = [json.loads(x) for x in a.tasks.read_bytes().splitlines()]
    code_tasks = {f"{t['source']}/{t['id']}": t for t in tasks if t["workload"] == "code_completion"}
    refs = {f"{r['source']}/{r['id']}": r["reference"][0] for r in tasks
            if r["workload"] in ("math_reasoning", "summarization")}
    if len(refs) != 16:
        p.error("expected all 16 pinned math and news references")
    report, cases = {}, []
    for path in a.runs:
        record = json.loads(path.read_bytes())
        if not record["completed"]:
            p.error(f"incomplete source run: {path}")
        run = next((r for r in record["runs"] if r["label"].startswith(f"mixed-c{a.concurrency}-")), None)
        if run is None:
            p.error(f"{path} has no mixed sweep at concurrency {a.concurrency}")
        stats = {"math": {}, "summarization": {}}
        for row in run["rows"]:
            key = row["key"]
            if a.code_cases and key in code_tasks:
                source = code_tasks[key]
                text = tokenizer.decode(row["token_ids"], skip_special_tokens=True)
                body = re.split(r"\n(?:class |def |#|if |print\(|@|```)", text, maxsplit=1)[0]
                cases.append({"key": key, "run": path.stem,
                              "program": source["prompt"] + body + "\n" + source["evaluation"]["test"] +
                                         "\ncheck(" + source["evaluation"]["entry_point"] + ")\n"})
            if key not in refs:
                continue
            text = tokenizer.decode(row["token_ids"], skip_special_tokens=True)
            if row["workload"] == "math_reasoning":
                gold = final_number(refs[key].rsplit("####", 1)[1])
                actual = final_number(text)
                stats["math"][key] = {"expected": str(gold), "extracted": str(actual) if actual is not None else None,
                                      "match": actual == gold}
            else:
                stats["summarization"][key] = rouge_l(text, refs[key])
        if len(stats["math"]) != 8 or len(stats["summarization"]) != 8:
            p.error(f"incomplete task coverage: {path}")
        stats["math_correct_out_of_8"] = sum(q["match"] for q in stats["math"].values())
        stats["mean_news_rouge_l_f1"] = statistics.mean(stats["summarization"].values())
        report[path.stem] = stats
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if a.code_cases:
        a.code_cases.write_text(json.dumps(cases) + "\n")


if __name__ == "__main__":
    main()
