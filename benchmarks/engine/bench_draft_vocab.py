"""Paired full vs reduced draft head with shared weights, graphs, inputs and target verifier."""

import argparse
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import torch

from gb10infer import Engine, SamplingParams
from bench_cpu import REFERENCE
from bench_native import HELD_OUT


def inspect_token(engine, inputs, params, seq, position, compare_ids):
    """Read the exact full target row that actually emitted the divergent token."""
    rid = engine._next_id + seq
    advance, project = engine._advance, engine.runner.logits
    detail = {}
    vector = None

    def observe(plan, hidden, events):
        nonlocal vector
        cursor = 0
        for w in plan:
            n = len(w.ids)
            count = int(w.base + n == len(w.req.prompt)) if w.prefill else n
            offset = position - len(w.req.output)
            if w.req.id == rid and 0 <= offset < count:
                row = cursor + offset
                break
            cursor += count
        else:
            return advance(plan, hidden, events)
        captured = []
        def save_logits(h):
            scores = project(h)
            captured.append((h, scores))
            return scores
        with patch.object(engine.runner, "logits", save_logits):
            result = advance(plan, hidden, events)
        if len(w.req.output) > position:
            h, scores = captured[0]
            vector = h[row].float().cpu()
            scores = scores[row].float()
            single = project(h[row:row + 1])[0].float()
            detail.update(target_input_lengths=[len(x.ids) for x in plan], head_rows=len(h),
                          emitted=w.req.output[position], argmax=scores.argmax().item(),
                          tied_max_ids=(scores == scores.max()).nonzero().flatten().tolist(),
                          compared_logits={i: scores[i].item() for i in compare_ids},
                          same_hidden_single_row_logits={i: single[i].item() for i in compare_ids})
        return result

    with patch.object(engine, "_advance", observe):
        ids = engine.generate(inputs, params)
    if vector is None or detail["emitted"] != detail["argmax"]:
        raise ValueError("missing or inconsistent verifier row")
    return ids[seq], detail, vector


def explain(engine, paired):
    result = {}
    prefix = paired["prefix"]
    for name, case in paired["cases"].items():
        for seq, pos in enumerate(case["first_difference"]):
            if pos is None:
                continue
            dense = case["token_ids"]["0"][seq]
            short = case["token_ids"][str(prefix)][seq]
            params = SamplingParams(max_new_tokens=len(dense), ignore_eos=True)
            rows, hidden = {}, {}
            for mode, depth, cap in (("dense_mtp", 2, 0), ("short_mtp", 2, prefix), ("target_only", 0, 0)):
                engine.depth, engine.draft_vocab_prefix = depth, cap
                ids, row, hidden[mode] = inspect_token(engine, case["prompts"], params, seq, pos,
                                                       [dense[pos], short[pos]])
                row["same_prefix_before_position"] = ids[:pos] == dense[:pos]
                if mode != "target_only":
                    row["reproduced_paired_sequence"] = ids == (dense if mode == "dense_mtp" else short)
                rows[mode] = row
            diff = hidden["dense_mtp"] - hidden["short_mtp"]
            result[f"{name}/{seq}/{pos}"] = {"modes": rows, "target_hidden_max_abs": diff.abs().max().item(),
                                              "target_hidden_unequal_elements": diff.count_nonzero().item()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--prefix", type=int, default=32768)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--defer-gdn", action="store_true")
    p.add_argument("--explain", type=Path, help="inspect the first divergent token of each pair in a saved run")
    a = p.parse_args()
    if a.rounds < 1 or not 0 < a.prefix < 248320:
        p.error("use positive rounds and a vocabulary prefix strictly between 0 and 248320")
    e = Engine(a.model, max_model_len=1024, max_seqs=8, mtp_depth=2, extension=a.extension,
               defer_gdn=a.defer_gdn, draft_vocab_prefix=a.prefix)
    if a.explain:
        try:
            paired = json.loads(a.explain.read_text())
            if paired["model"] != a.model.name or paired["defer_gdn"] != a.defer_gdn:
                raise ValueError("model revision or GDN mode differs from the paired run")
            a.output.write_text(json.dumps(explain(e, paired), indent=2) + "\n")
        finally:
            e.close()
        return
    ref = json.loads(REFERENCE.read_text())["offline_runs"]["native-graph-2"]
    prompts = [e.tokenizer.encode(e.tokenizer.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
               add_generation_prompt=True, enable_thinking=False), add_special_tokens=False) for t in HELD_OUT]
    cases = {}
    for name, suite in (("mixed", ref), ("counting", ref["counting_control"])):
        for b in (1, 8):
            cases[f"{name}_{b}"] = (suite["prompts"][:b], 32, suite["cases"][str(b)]["token_ids"])
    cases["held_out_8"] = (prompts, 64, None)
    report = {"model": a.model.name, "prefix": a.prefix, "defer_gdn": a.defer_gdn, "cases": {}}
    try:
        for name, (inputs, length, frozen) in cases.items():
            params = SamplingParams(max_new_tokens=length, ignore_eos=True)
            expected, results = {}, {0: [], a.prefix: []}
            for prefix in results:
                e.draft_vocab_prefix = prefix
                expected[prefix] = e.generate(inputs, params)
                if expected[prefix] != e.generate(inputs, params):
                    raise ValueError(f"unstable warmup at {name}, {prefix}")
            if frozen and expected[0] != frozen:
                raise ValueError(f"dense generation differs from frozen output at {name}")
            for rep in range(a.rounds):
                for prefix in ((0, a.prefix) if rep % 2 == 0 else (a.prefix, 0)):
                    e.draft_vocab_prefix = prefix
                    old = e.metrics.copy()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    ids = e.generate(inputs, params)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if ids != expected[prefix] or any(len(row) != length for row in ids):
                        raise ValueError(f"unstable output at {name}, {prefix}")
                    results[prefix].append({"seconds": elapsed, "counters": dict(e.metrics - old)})
            diffs = [next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), None)
                     for left, right in zip(expected[0], expected[a.prefix])]
            speeds = {k: length * len(inputs) / statistics.median(s["seconds"] for s in v)
                      for k, v in results.items()}
            report["cases"][name] = {"prompts": inputs, "token_ids": expected, "first_difference": diffs,
                                     "samples": results, "median_output_tok_s": speeds}
            a.output.write_text(json.dumps(report, indent=2) + "\n")
            print(name, speeds, "first difference", diffs, flush=True)
    finally:
        e.close()


if __name__ == "__main__":
    main()
