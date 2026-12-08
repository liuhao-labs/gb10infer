"""Paired offline generation on a single patched vLLM 26.07 worker, eager mode."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from torch.utils._python_dispatch import TorchDispatchMode


PROMPTS = [
    "用两句话解释为什么二分查找要求数组有序。",
    "Write a Python function that computes the triangular number of n.",
    "List the first twelve square numbers and explain the pattern.",
    "一段录音有四分钟，采样率为每秒一万六千次，共有多少个样本？",
    "Explain how an LRU cache responds to repeated reads.",
    "Complete the sequence and explain: 1, 1, 2, 3, 5, 8.",
    "用中文解释数据库索引为什么会占用额外空间。",
    "Give a short example of a for loop in C++.",
]


class CountFusionCalls(TorchDispatchMode):
    def __init__(self, counts):
        super().__init__()
        self.counts = counts

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.namespace == "gb10infer":
            name = func._schema.name
            self.counts[name] = self.counts.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def set_route(worker, enabled, observe=False, fusion="mtp"):
    runner = worker.model_runner
    layers = [m for m in runner.drafter.model.modules() if hasattr(m, "use_gb10_mtp_norm")]
    if len(layers) != 1:
        raise RuntimeError(f"Expected one patched MTP input, got {len(layers)}")
    layer = layers[0]
    target_norms = [m for m in runner.model.modules() if hasattr(m, "use_gb10_residual_norm")]
    draft_norms = [m for m in runner.drafter.model.modules() if hasattr(m, "use_gb10_residual_norm")]
    if fusion in ("both", "residual") and len(target_norms) != 64:
        raise RuntimeError(f"Expected 64 target RMSNorm modules, got {len(target_norms)}")
    if enabled is None:
        return layer.use_gb10_mtp_norm
    layer.use_gb10_mtp_norm = enabled and fusion in ("both", "mtp")
    for norm in target_norms + draft_norms:
        norm.use_gb10_residual_norm = enabled and fusion in ("both", "residual")
    if observe:
        counts = {"fc": 0, "separate_embedding_norm": 0}

        def count(name):
            def hook(_module, _args):
                counts[name] += 1
            return hook

        layer._probe_counts = counts
        layer._probe_hooks = [layer.fc.register_forward_pre_hook(count("fc")),
                              layer.pre_fc_norm_embedding.register_forward_pre_hook(count("separate_embedding_norm"))]
        layer._probe_mode = CountFusionCalls(counts)
        layer._probe_mode.__enter__()
    return True


def finish_observation(worker):
    layer = next(m for m in worker.model_runner.drafter.model.modules() if hasattr(m, "_probe_hooks"))
    for hook in layer._probe_hooks:
        hook.remove()
    layer._probe_mode.__exit__(None, None, None)
    result = layer._probe_counts
    del layer._probe_hooks, layer._probe_counts, layer._probe_mode
    return result


class FusionBenchmarkWorker:
    """Worker-side test hooks, addressable by name in both vLLM process modes."""

    gb10_set_route = set_route
    gb10_finish_observation = finish_observation


def counters(llm):
    return {v.name: v.value for v in llm.get_metrics()
            if v.name.startswith("vllm:spec_decode_num_") and hasattr(v, "value")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", default=6, type=int)
    parser.add_argument("--tokens", default=64, type=int)
    parser.add_argument("--fusion", choices=("mtp", "residual", "both"), default="mtp")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    inputs = []
    for prompt in PROMPTS:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs.append({"prompt_token_ids": tokenizer.encode(chat, add_special_tokens=False)})
    llm = LLM(model=str(args.model), dtype="bfloat16", language_model_only=True, enforce_eager=True,
              max_model_len=1024, max_num_seqs=8, max_num_batched_tokens=512, seed=1234,
              gpu_memory_utilization=0.27, kv_cache_memory_bytes=3 * 1024**3, enable_prefix_caching=False,
              worker_extension_cls="bench_mtp_generation.FusionBenchmarkWorker",
              speculative_config={"method": "mtp", "num_speculative_tokens": 2}, disable_log_stats=False)
    try:
        compare_routes(llm, inputs, args)
    finally:
        llm.llm_engine.engine_core.shutdown()


def compare_routes(llm, inputs, args):
    if llm.collective_rpc("gb10_set_route", args=(None, False, args.fusion)) != [True]:
        raise RuntimeError("Fusion was not enabled at draft worker initialization")
    sampling = SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True)
    warm = SamplingParams(temperature=0, max_tokens=6, ignore_eos=True)
    observations = []
    for enabled in (False, True):
        llm.collective_rpc("gb10_set_route", args=(enabled, True, args.fusion))
        llm.generate(inputs, warm, use_tqdm=False)
        obs, = llm.collective_rpc("gb10_finish_observation")
        assert obs["fc"] > 0
        use_mtp = enabled and args.fusion in ("mtp", "both")
        assert obs["separate_embedding_norm"] == (0 if use_mtp else obs["fc"])
        assert obs.get("gb10infer::mtp_norm_concat", 0) == (obs["fc"] if use_mtp else 0)
        assert (obs.get("gb10infer::residual_rmsnorm", 0) > 0) == (enabled and args.fusion in ("residual", "both"))
        observations.append({"fused": enabled, **obs})
    records, reference_ids, mismatches = [], {}, []
    for batch in (1, 8):
        # Warm the exact batch shape and generation length on both routes.
        for enabled in (False, True):
            llm.collective_rpc("gb10_set_route", args=(enabled, False, args.fusion))
            llm.generate(inputs[:batch], sampling, use_tqdm=False)
        for pair in range(args.pairs):
            for enabled in ((False, True) if pair % 2 == 0 else (True, False)):
                llm.collective_rpc("gb10_set_route", args=(enabled, False, args.fusion))
                before = counters(llm)
                start = time.perf_counter()
                result = llm.generate(inputs[:batch], sampling, use_tqdm=False)
                elapsed = time.perf_counter() - start
                ids = [list(r.outputs[0].token_ids) for r in result]
                assert len(ids) == batch and all(len(output) == args.tokens for output in ids)
                if batch not in reference_ids:
                    reference_ids[batch] = ids
                if ids != reference_ids[batch]:
                    for request, (expected, actual) in enumerate(zip(reference_ids[batch], ids)):
                        if expected != actual:
                            pos = next(i for i, (a, b) in enumerate(zip(expected, actual)) if a != b)
                            mismatches.append({"batch": batch, "pair": pair, "fused": enabled,
                                               "request": request, "first_difference": pos,
                                               "expected": expected[pos], "actual": actual[pos]})
                tokens = sum(map(len, ids))
                deltas = {k: v - before.get(k, 0) for k, v in counters(llm).items()}
                row = {"batch": batch, "pair": pair, "fused": enabled, "tokens": tokens,
                       "elapsed_s": elapsed, "output_tok_s": tokens / elapsed, "spec_metrics": deltas}
                print(row, flush=True)
                records.append(row)
    args.output.write_text(json.dumps({"model_revision": args.model.name, "mtp_depth": 2, "eager": True,
        "fusion": args.fusion,
        "raw_weight_bf16": True, "output_limit": args.tokens, "prompt_tokens": [len(p["prompt_token_ids"]) for p in inputs],
        "route_checks": observations, "greedy_token_sha256": {b: hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        for b, ids in reference_ids.items()}, "greedy_differences": mismatches, "records": records}, indent=2) + "\n")
    if mismatches:
        raise AssertionError(f"Greedy token IDs diverged; details saved to {args.output}")


if __name__ == "__main__":
    main()
