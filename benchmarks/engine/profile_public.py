"""Profile admission and steady decode on pinned public64 or ShareGPT requests."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import torch

from bench_config import add_engine_args, add_nvfp4_args, load_engine
from bench_public import prepare_tasks
from gb10infer import SamplingParams


@contextmanager
def runner_events(runner):
    """Elapsed stream intervals, collected without synchronizing each call."""
    events = defaultdict(list)

    def timed(method, name):
        def call(*args, **kwargs):
            label = name
            if name == "forward":
                label = "draft_forward" if len(args) > 2 or kwargs.get("previous") is not None else "target_forward"
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.nvtx.range(label):
                start.record()
                value = method(*args, **kwargs)
                end.record()
            events[label].append((start, end))
            return value
        return call

    with ExitStack() as stack:
        for name in ("forward", "logits", "propose"):
            stack.enter_context(patch.object(runner, name, timed(getattr(runner, name), name)))
        yield events


def replay(engine, tasks, name, steps, record, *, after_output=1, late=False):
    params = SamplingParams(max_new_tokens=1024)
    pending = {engine.add_request(t["ids"], params): t["key"] for t in tasks}
    outputs = {k: [] for k in pending.values()}
    counts, stats = {}, {}

    def advance():
        for event in engine.step():
            outputs[pending[event.request_id]].extend(event.token_ids)

    try:
        for phase in ("admission", "decode"):
            counters = engine.metrics.copy()
            active = []
            starting_lengths = {key: len(ids) for key, ids in outputs.items()}
            timing = record and (not late or phase == "decode")
            region = torch.cuda.nvtx.range(f"generation/{name}-{phase}") if timing else nullcontext()
            if late and timing:
                torch.cuda.cudart().cudaProfilerStart()
            try:
                with region, runner_events(engine.runner) if timing else nullcontext({}) as events:
                    if phase == "admission":
                        while any(len(ids) < after_output for ids in outputs.values()):
                            if not engine.has_unfinished:
                                raise ValueError("request ended before the requested profiling offset")
                            advance()
                    else:
                        for _ in range(steps):
                            active.append(len(engine.active))
                            if not engine.has_unfinished:
                                break
                            advance()
                    torch.cuda.synchronize()
            finally:
                if late and timing:
                    torch.cuda.cudart().cudaProfilerStop()
            stats[phase] = {key: {"calls": len(pairs), "stream_ms": sum(a.elapsed_time(b) for a, b in pairs)}
                            for key, pairs in events.items()}
            counts[phase] = {"counters": dict(engine.metrics - counters), "active_before_steps": active,
                             "starting_output_tokens": starting_lengths}
        return {"token_ids": outputs, "phase_counts": counts, "runner": stats}
    finally:
        for rid in pending:
            engine.cancel(rid)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_engine_args(p, default_kv_gib=12)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6)
    add_nvfp4_args(p)
    p.add_argument("--late-task", help="profile only steady decode on this public request after generating a prefix")
    p.add_argument("--after-output", type=int, default=512, help="natural output tokens to reach for --late-task")
    a = p.parse_args()
    if a.engine != "native" or a.max_seqs < 8 or a.steps < 1 or (a.mtp and not a.draft_vocab_prefix):
        p.error("requires the native engine, at least eight slots, positive steps and a reduced head for MTP")
    if a.mlp_nvfp4 and a.fp8 != "off":
        p.error("--mlp-nvfp4 requires --fp8 off")
    tasks, _, _ = prepare_tasks(a.tasks, a.model)
    if tasks[0]["key"].startswith("sharegpt/"):
        wave = tasks[:8]
        cases = [(f"c{len(wave)}-sharegpt", wave)]
    else:
        wave = tasks[8:16]
        cases = [(f"c1-{task['workload']}", [task]) for task in wave] + [("c8-mixed", wave)]
    offset = 1
    if a.late_task:
        batch = [t for t in tasks if t["key"] == a.late_task]
        if len(batch) != 1 or not 1 <= a.after_output < 1024:
            p.error("--late-task requires a pinned request key and an output offset in 1..1023")
        wave = batch
        cases = [(f"c1-late-{batch[0]['workload']}", batch)]
        offset = a.after_output
    engine, capacity = load_engine(a, mlp_nvfp4=a.mlp_nvfp4, mtp_w4a16=a.mtp_w4a16,
                                   gdn_input_w4a16=a.gdn_input_w4a16)
    report = {"model_revision": a.model.name, "capacity": capacity, "steps": a.steps, "after_output": offset,
              "task_inputs": {t["key"]: len(t["ids"]) for t in wave}, "cases": {},
              "target_mlp_nvfp4": a.mlp_nvfp4, "mtp_w4a16": a.mtp_w4a16,
              "gdn_input_w4a16": a.gdn_input_w4a16, "qwen4_gdn_input": a.qwen4_gdn_input, "mtp": a.mtp}
    try:
        gold = {}
        for _ in range(1 if a.late_task else 2):
            for label, batch in cases:
                gold[label] = replay(engine, batch, label, a.steps, False, after_output=offset)["token_ids"]
        if not a.late_task:
            torch.cuda.cudart().cudaProfilerStart()
        try:
            for label, batch in cases:
                result = replay(engine, batch, label, a.steps, True, after_output=offset, late=bool(a.late_task))
                if result["token_ids"] != gold[label]:
                    raise ValueError(f"trace changed generated tokens in {label}")
                report["cases"][label] = result
        finally:
            if not a.late_task:
                torch.cuda.cudart().cudaProfilerStop()
    finally:
        engine.close()
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
