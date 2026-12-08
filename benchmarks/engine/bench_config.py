"""Shared engine and memory settings for the GB10 offline generation benchmarks."""

import argparse
from inspect import signature
import json
from pathlib import Path


def context_limit(value):
    if value in ("auto", "-1"):
        return None
    limit = int(value)
    if limit < 1:
        raise argparse.ArgumentTypeError("use a positive context length or auto")
    return limit


def add_engine_args(p, default_kv_gib=3, *, default_mtp=0):
    p.add_argument("--engine", choices=("native", "vllm"), required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--extension", type=Path)
    p.add_argument("--mtp", type=int, default=default_mtp, help="MTP draft depth (default: %(default)s, 0 disables MTP)")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--draft-vocab-prefix", type=int, default=None if default_mtp == 4 else 0)
    p.add_argument("--defer-gdn", action=argparse.BooleanOptionalAction, default=None if default_mtp == 4 else False)
    p.add_argument("--sleep-on-readback", action="store_true")
    p.add_argument("--fp8", choices=("off", "draft", "linear"), default="off")
    p.add_argument("--adaptive-mtp", action="store_true")
    p.add_argument("--suffix-draft-tokens", type=int, default=0)
    p.add_argument("--max-model-len", type=context_limit, help="context ceiling including output, default: model and cache capacity")
    p.add_argument("--kv-cache-gib", type=int, default=default_kv_gib, help="KV pool budget in GiB")
    p.add_argument("--max-seqs", type=int, default=8, help="maximum simultaneous requests in the engine")


def add_nvfp4_args(p):
    p.add_argument("--mlp-nvfp4", choices=("w4a16", "w4a4"), help="quantize the 32 native target MLPs")
    p.add_argument("--mtp-w4a16", action="store_true", help="use W4A16 for the native MTP projections and prefix")
    p.add_argument("--gdn-input-w4a16", action="store_true", help="quantize the native target GDN input projections")
    p.add_argument("--qwen4-gdn-input", choices=("bf16", "fp8", "nvfp4"), default="bf16",
                   help="precision of the native Qwen4 target GDN QKV and z projections")


def load_engine(a, *, mlp_nvfp4=None, mlp_input_scales=None, mtp_w4a16=False, gdn_input_w4a16=False):
    if a.kv_cache_gib < 1 or a.max_seqs < 1 or (a.max_model_len is not None and a.max_model_len < 1):
        raise ValueError("sequence count, context override and KV budget must be positive")
    kv_bytes = a.kv_cache_gib * 1024**3
    qwen4_gdn_input = getattr(a, "qwen4_gdn_input", "bf16")
    # Pin the replay configuration even when measuring an archived engine with different defaults.
    native_four = a.engine == "native" and a.mtp == 4
    if a.draft_vocab_prefix is None:
        a.draft_vocab_prefix = 32768 if native_four else 0
    if a.defer_gdn is None:
        a.defer_gdn = native_four
    if a.engine == "vllm":
        from vllm import LLM
        if (a.draft_vocab_prefix or a.defer_gdn or a.sleep_on_readback or a.fp8 != "off"
                or a.adaptive_mtp or a.suffix_draft_tokens or mlp_nvfp4 or mtp_w4a16 or gdn_input_w4a16
                or qwen4_gdn_input != "bf16"):
            raise ValueError("the selected specialization options require --engine native")
        options = {"speculative_config": {"method": "mtp", "num_speculative_tokens": a.mtp}} if a.mtp else {}
        if json.loads((a.model / "config.json").read_bytes()).get("model_type") == "qwen4_moe":
            options.update(trust_remote_code=True, engram_config={"disk_offload": True})
        e = LLM(model=str(a.model), dtype="bfloat16", language_model_only=True,
                enforce_eager=a.eager, max_model_len=a.max_model_len or -1, max_num_seqs=a.max_seqs,
                max_num_batched_tokens=512, enable_chunked_prefill=True, long_prefill_token_threshold=256,
                enable_prefix_caching=False, seed=1234, gpu_memory_utilization=0.27,
                kv_cache_memory_bytes=kv_bytes, disable_log_stats=False, **options)
        return e, e.llm_engine.model_config.max_model_len
    from gb10infer import Engine
    from gb10infer.cache import PAGE, pages_for
    c = json.loads((a.model / "config.json").read_text())["text_config"]
    layers = sum(kind in ("full_attention", "indexed_attention") for kind in c["layer_types"]) + int(a.mtp > 0)
    bytes_per_token = 2 * 2 * layers * c["num_key_value_heads"] * c["head_dim"]  # K and V, BF16
    page_bytes = PAGE * bytes_per_token
    pages = kv_bytes // page_bytes
    capacity = min(c["max_position_embeddings"], pages * PAGE)
    limit = a.max_model_len or capacity
    if limit > capacity:
        raise ValueError(f"context override {limit} exceeds model/KV budget capacity {capacity}")
    # Pass opt-in parameters only when selected, so historical engines can still be timed.
    options = {"suffix_draft_tokens": a.suffix_draft_tokens} if a.suffix_draft_tokens else {}
    # The original W4A16 benchmark packed target MLPs after constructing the engine.
    pack_after_load = mlp_nvfp4 and "mlp_nvfp4" not in signature(Engine).parameters
    if mlp_nvfp4 and not pack_after_load:
        options.update(mlp_nvfp4=mlp_nvfp4, mlp_input_scales=mlp_input_scales)
    if mtp_w4a16:
        options["mtp_w4a16"] = True
    if gdn_input_w4a16:
        options["gdn_input_w4a16"] = True
    if qwen4_gdn_input != "bf16":
        options["qwen4_gdn_input"] = qwen4_gdn_input
    e = Engine(a.model, max_model_len=limit, max_seqs=a.max_seqs, chunk_size=256, token_budget=512,
               cache_pages=min(pages, a.max_seqs * pages_for(limit)), mtp_depth=a.mtp, cuda_graphs=not a.eager,
               extension=a.extension, draft_vocab_prefix=a.draft_vocab_prefix, defer_gdn=a.defer_gdn,
               sleep_on_readback=a.sleep_on_readback, fp8=a.fp8, adaptive_mtp=a.adaptive_mtp, **options)
    if pack_after_load:
        from gb10infer.nvfp4 import pack_target_mlps
        pack_target_mlps(e.runner, mlp_nvfp4, mlp_input_scales)
    return e, limit


def engine_counters(engine, backend):
    if backend == "native":
        return dict(engine.metrics)
    return {v.name: v.value for v in engine.get_metrics()
            if v.name.startswith("vllm:spec_decode_num_") and hasattr(v, "value")}


def _cuda_allocator_snapshot(worker=None, reset_peaks=False):
    import torch
    device = torch.cuda.current_device() if worker is None else worker.device
    torch.cuda.synchronize(device)
    if reset_peaks:
        torch.cuda.reset_peak_memory_stats(device)
    stats = torch.cuda.memory_stats(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {**{k: stats[k] for k in ("allocated_bytes.all.current", "allocated_bytes.all.peak",
                                     "reserved_bytes.all.current", "reserved_bytes.all.peak")},
            "device_memory_free_bytes": free_bytes, "device_memory_total_bytes": total_bytes}


def cuda_allocator_snapshot(engine, backend, *, reset_peaks=False):
    if backend == "vllm":
        snapshot, = engine.collective_rpc(_cuda_allocator_snapshot, kwargs={"reset_peaks": reset_peaks})
        return snapshot
    return _cuda_allocator_snapshot(reset_peaks=reset_peaks)


def close_engine(engine, backend):
    if backend == "native":
        engine.close()
    else:
        engine.llm_engine.engine_core.shutdown()
