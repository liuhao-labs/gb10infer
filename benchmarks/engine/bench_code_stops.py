"""Time the eight public64 HumanEval completions with live BigCode stopping criteria."""

import argparse
import json
from pathlib import Path
import time

import torch

from bench_config import add_engine_args, load_engine
from bench_public import prepare_tasks
from gb10infer import SamplingParams


# bigcode-evaluation-harness, bigcode_eval/tasks/humaneval.py at 5f42b34.
STOPS = ("\nclass", "\ndef", "\n#", "\n@", "\nprint", "\nif", "\n```", "<file_sep>")


def complete(engine, task):
    ids = []
    text = ""
    reason = None
    before = engine.metrics.copy()
    torch.cuda.synchronize()
    start = time.perf_counter()
    rid = engine.add_request(task["ids"], SamplingParams(max_new_tokens=1024))
    try:
        while reason is None:
            for event in engine.step():
                ids.extend(event.token_ids)
                text = engine.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                matches = [(offset, marker) for marker in STOPS if (offset := text.find(marker)) >= 0]
                if matches:
                    cut, reason = min(matches)
                    text = text[:cut]
                    engine.cancel(rid)
                else:
                    reason = event.finish_reason
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    finally:
        if engine.has_unfinished:
            engine.cancel(rid)
    return {"key": task["key"], "input_tokens": len(task["ids"]), "wall_s": seconds, "stop": reason,
            "visible_tokens": len(engine.tokenizer.encode(text, add_special_tokens=False)),
            "body": text, "received_ids": ids, "counters": dict(engine.metrics - before)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_engine_args(p, default_kv_gib=12)
    p.add_argument("--tasks", type=Path, required=True, help="public64 JSONL with references")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--code-cases", type=Path, required=True)
    p.add_argument("--pairs", type=int, default=2)
    a = p.parse_args()
    if a.engine != "native" or not a.suffix_draft_tokens or a.pairs < 1:
        p.error("requires two native MTP modes and at least one pair")
    _, groups, _ = prepare_tasks(a.tasks, a.model)
    tasks = groups["code_completion"]
    originals = {f"{v['source']}/{v['id']}": v for line in a.tasks.read_bytes().splitlines()
                 if (v := json.loads(line))["workload"] == "code_completion"}
    engine, _ = load_engine(a)
    modes = (0, a.suffix_draft_tokens)
    runs, cases, gold = [], [], {}
    try:
        for mode in modes:
            engine.suffix_draft_tokens = mode
            rows = [complete(engine, t) for t in tasks]
            gold[mode] = [r["received_ids"] for r in rows]
            for row in rows:
                src = originals[row["key"]]
                cases.append({"key": row["key"], "run": f"suffix-{mode}",
                              "program": src["prompt"] + row["body"] + "\n" + src["evaluation"]["test"] +
                                         "\ncheck(" + src["evaluation"]["entry_point"] + ")\n"})
        for pair in range(a.pairs):
            for mode in (modes if pair % 2 == 0 else reversed(modes)):
                engine.suffix_draft_tokens = mode
                rows = [complete(engine, t) for t in tasks]
                if [r["received_ids"] for r in rows] != gold[mode]:
                    raise ValueError("code output differs from warmup")
                runs.append({"pair": pair, "suffix_draft_tokens": mode, "rows": rows})
    finally:
        engine.close()
    a.output.write_text(json.dumps({"model_revision": a.model.name, "mtp": a.mtp, "stops": STOPS,
                                   "runs": runs}, separators=(",", ":")) + "\n")
    a.code_cases.write_text(json.dumps(cases) + "\n")


if __name__ == "__main__":
    main()
