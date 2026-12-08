"""Time the same pretokenized offline workload in one engine per process."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from bench_config import add_engine_args, close_engine, engine_counters, load_engine

PROMPTS = (
    "用两句话解释为什么二分查找要求数组有序。",
    "Write a Python function that computes the triangular number of n.",
    "List the first twelve square numbers and explain the pattern.",
    "一段录音有四分钟，采样率为每秒一万六千次，共有多少个样本？",
    "Explain how an LRU cache responds to repeated reads.",
    "Complete the sequence and explain: 1, 1, 2, 3, 5, 8.",
    "用中文解释数据库索引为什么会占用额外空间。",
    "Give a short example of a for loop in C++.",
)

HELD_OUT = (
    "一块浮冰漂在盐水中。用中文解释它融化后液面可能怎样变化。",
    "Give a SQL query that returns the latest order per customer and explain tie handling.",
    "用一段自然的对话解释成语「刻舟求剑」。",
    "Describe how pressure changes the boiling point of water at high altitude.",
    "日本語で、春と秋の気候を二文で比較してください。",
    "Écris un court dialogue entre une libraire et un lecteur qui cherche un roman.",
    "Write a Rust function that merges two sorted slices without changing either input.",
    "计算 13/24 与 5/18 的差，以最简分数回答并写出过程。",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_engine_args(p, default_mtp=4)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--counting-control", action="store_true", help="also run a predictable numeric continuation")
    p.add_argument("--held-out", action="store_true", help="also run eight multilingual 64-token continuations")
    a = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    prompts = [tok.encode(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                          add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
               for t in PROMPTS]
    start = time.perf_counter()
    engine, max_model_len = load_engine(a)
    if a.engine == "vllm":
        from vllm import SamplingParams

        def generate(inputs):
            out = engine.generate([{"prompt_token_ids": x} for x in inputs], params, use_tqdm=False)
            return [list(item.outputs[0].token_ids) for item in out]
    else:
        from gb10infer import SamplingParams

        def generate(inputs):
            return engine.generate(inputs, params)

    result = {"engine": a.engine, "mtp_depth": a.mtp, "eager": a.eager, "model_revision": a.model.name,
              "load_wall_s": time.perf_counter() - start, "prompts": prompts, "cases": {},
              "max_model_len": max_model_len, "max_seqs": a.max_seqs, "chunk_size": 256, "token_budget": 512,
              "max_model_len_requested": a.max_model_len, "kv_cache_gib": a.kv_cache_gib}
    suites = [result]
    if a.counting_control:
        counting = ["Continue the sequence, one number after another.\n" +
                    ", ".join(str(n) for n in range(i + 1, i + 17)) + "," for i in range(8)]
        result["counting_control"] = {"prompts": [tok.encode(t, add_special_tokens=False) for t in counting],
                                      "cases": {}}
        suites.append(result["counting_control"])
    if a.held_out:
        result["held_out"] = {"prompts": [tok.encode(tok.apply_chat_template([{"role": "user", "content": t}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False),
                                           add_special_tokens=False) for t in HELD_OUT], "cases": {}}
        suites.append(result["held_out"])
    try:
        for suite in suites:
            held_out = suite is result.get("held_out")
            length = 64 if held_out else a.tokens
            params = (SamplingParams(max_new_tokens=length, ignore_eos=True) if a.engine == "native"
                      else SamplingParams(temperature=0, max_tokens=length, ignore_eos=True))
            for n in ((8,) if held_out else (1, 8)):
                inputs = suite["prompts"][:n]
                reference = generate(inputs)
                times, different = [], []
                before = engine_counters(engine, a.engine)
                for rep in range(a.rounds):
                    start = time.perf_counter()
                    ids = generate(inputs)
                    times.append(time.perf_counter() - start)
                    if len(ids) != n or any(len(t) != length for t in ids):
                        raise RuntimeError(f"Incomplete generation at batch {n}")
                    if ids != reference:
                        different.append(rep)
                suite["cases"][n] = {"token_ids": reference, "seconds": times, "different_rounds": different,
                                     "counters": {k: v - before.get(k, 0) for k, v in engine_counters(engine, a.engine).items()},
                                     "median_output_tok_s": n * length / statistics.median(times)}
                print(n, suite["cases"][n]["median_output_tok_s"], "different rounds", different, flush=True)
        if a.engine == "native":
            result["native_options"] = {"defer_gdn": a.defer_gdn, "draft_vocab_prefix": a.draft_vocab_prefix,
                                        "sleep_on_readback": a.sleep_on_readback, "fp8": a.fp8,
                                        "adaptive_mtp": a.adaptive_mtp, "suffix_draft_tokens": a.suffix_draft_tokens}
            result["scheduler_totals"] = dict(engine.metrics)
            result["captured_graphs"] = len(engine.runner.graphs)
            result["runtime_imported_heavy_engines"] = [k for k in ("vllm", "sglang") if k in sys.modules]
            assert not result["runtime_imported_heavy_engines"]
        a.output.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        close_engine(engine, a.engine)


if __name__ == "__main__":
    main()
