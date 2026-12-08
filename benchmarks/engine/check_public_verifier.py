"""Inspect the target logits at a public request's first divergent output token."""

import argparse
import json
from pathlib import Path

import torch

from bench_config import add_engine_args, load_engine
from bench_draft_vocab import inspect_token
from bench_public import prepare_tasks
from compare_public_runs import output_diffs, read_run, splits
from gb10infer import SamplingParams


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_engine_args(p, default_kv_gib=12)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--keys", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.engine != "native" or not a.suffix_draft_tokens:
        p.error("requires native MTP with a suffix budget")
    records = [read_run(f) for f in (a.baseline, a.candidate)]
    runs = [splits(r)["mixed-c1"][0] for r in records]
    diffs = output_diffs(*runs)
    tasks, _, _ = prepare_tasks(a.tasks, a.model)
    prompts = {t["key"]: t["ids"] for t in tasks}
    engine, _ = load_engine(a)
    report = {}
    try:
        for key in a.keys:
            if key not in diffs or key not in prompts:
                raise ValueError(f"no recorded C=1 divergence for {key}")
            pos = diffs[key]["first_position_zero_based"]
            frozen = [next(row["token_ids"] for row in run["rows"] if row["key"] == key) for run in runs]
            if pos == min(map(len, frozen)):
                raise ValueError(f"only the output lengths differ for {key}")
            choices = [ids[pos] for ids in frozen]
            # Leave enough output budget for both modes to make their normal proposals at pos.
            params = SamplingParams(max_new_tokens=min(records[0]["max_output"], pos + 16))
            details, h = {}, []
            for mode, expected in zip((0, a.suffix_draft_tokens), frozen, strict=True):
                engine.suffix_draft_tokens = mode
                ids, row, hidden = inspect_token(engine, [prompts[key]], params, 0, pos, choices)
                if ids[:pos + 1] != expected[:pos + 1]:
                    raise ValueError(f"could not reproduce the recorded prefix at {key}/{pos}")
                details[str(mode)] = row
                h.append(hidden)
            report[key] = {"position_zero_based": pos, "target_rows": details,
                           "hidden_cosine": torch.nn.functional.cosine_similarity(*h, dim=0).item(),
                           "hidden_max_abs_diff": (h[1] - h[0]).abs().max().item()}
    finally:
        engine.close()
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
