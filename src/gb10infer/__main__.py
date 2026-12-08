import argparse
from contextlib import nullcontext

def main():
    p = argparse.ArgumentParser(prog="gb10infer")
    p.add_argument("mode", choices=("generate", "serve"))
    p.add_argument("--model", required=True)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-seqs", type=int, default=8)
    p.add_argument("--token-budget", type=int, default=512)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument("--cache-pages", type=int)
    p.add_argument("--mtp-depth", type=int, default=4, help="MTP draft depth (default: fixed 4, 0 disables MTP)")
    p.add_argument("--adaptive-mtp", action="store_true", help="start at two drafts and extend up to --mtp-depth 3 or 4")
    p.add_argument("--suffix-draft-tokens", type=int, default=0,
                   help="append up to eight history-matched guesses to MTP when one request is active")
    p.add_argument("--defer-gdn", action=argparse.BooleanOptionalAction,
                   help="fuse accepted GDN state updates into the next target step (default: on at depth 4)")
    p.add_argument("--draft-vocab-prefix", type=int,
                   help="draft prefix size, with verifier-selected tail IDs (32768 at depth 4, otherwise 0 for the full head)")
    p.add_argument("--sleep-on-readback", action="store_true", help="asynchronously upload metadata and sleep for token IDs")
    p.add_argument("--extension")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--expert-parallel", action="store_true", help="experimental two-GB10 sharding of Qwen4 W4A16 target experts")
    p.add_argument("--fp8", choices=("off", "draft", "linear"), default="off",
                   help="quantize MTP projections only, or also target-layer projections, with a BF16 target LM head")
    p.add_argument("--mlp-nvfp4", choices=("w4a16", "w4a4"), help="quantize the 32 target MLPs")
    p.add_argument("--gdn-input-w4a16", action="store_true",
                   help="use NVFP4 weights and BF16 activations for target GDN input projections")
    p.add_argument("--qwen4-gdn-input", choices=("bf16", "fp8", "nvfp4"), default="bf16",
                   help="Qwen4 target GDN QKV and z projection precision (b/a gates use BF16)")
    p.add_argument("--mtp-w4a16", action="store_true",
                   help="use W4A16 for 9B draft projections or the Qwen4 INT4 checkpoint's draft shortlist")
    p.add_argument("--prompt")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if args.mode == "generate" and not args.prompt:
        p.error("generate requires --prompt")
    if args.expert_parallel:
        from .expert_parallel import expert_parallel_group
        group = expert_parallel_group()
    else:
        group = nullcontext()
    with group as parallel:
        run(args, parallel)


def run(args, parallel):
    from . import Engine, SamplingParams
    engine = Engine(args.model, max_model_len=args.max_model_len, max_seqs=args.max_seqs,
                    token_budget=args.token_budget, chunk_size=args.chunk_size,
                    cache_pages=args.cache_pages, mtp_depth=args.mtp_depth, extension=args.extension,
                    expert_parallel=parallel, device=parallel.device if parallel is not None else "cuda:0",
                    cuda_graphs=not args.eager, defer_gdn=args.defer_gdn, draft_vocab_prefix=args.draft_vocab_prefix,
                    sleep_on_readback=args.sleep_on_readback, fp8=args.fp8, adaptive_mtp=args.adaptive_mtp,
                    suffix_draft_tokens=args.suffix_draft_tokens, mlp_nvfp4=args.mlp_nvfp4,
                    mtp_w4a16=args.mtp_w4a16, gdn_input_w4a16=args.gdn_input_w4a16,
                    qwen4_gdn_input=args.qwen4_gdn_input)
    if parallel is not None:
        import torch.distributed as dist
        dist.barrier()
        if parallel.rank == 1:
            try:
                parallel.follow(engine)
            finally:
                engine.close()
            return
    if args.mode == "serve":
        from .server import serve
        serve(engine, args.host, args.port)
    else:
        try:
            prompt = engine.tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                         tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False)
            ids, = engine.generate([prompt], SamplingParams(max_new_tokens=args.max_tokens))
            print(engine.tokenizer.decode(ids, skip_special_tokens=True))
        finally:
            engine.close()


if __name__ == "__main__":
    main()
