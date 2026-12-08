"""Teacher-forced comparison with the official Transformers model, one resident model at a time."""

import argparse
import json
from pathlib import Path

import torch


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--baseline-json", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--fp8", choices=("off", "linear"), default="off")
    args = p.parse_args()
    bench = json.loads(args.baseline_json.read_text())
    # Include several teacher-forced generated tokens and an irregular chunk boundary.
    ids = [prompt + answer[:8] for prompt, answer in zip(bench["prompts"], bench["cases"]["8"]["token_ids"])]
    positions = [[0, 7, len(prompt) - 1, len(seq) - 4, len(seq) - 1] for prompt, seq in zip(bench["prompts"], ids)]
    if args.output is None:
        from transformers import Qwen3_5ForConditionalGeneration
        model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16,
                    local_files_only=True, attn_implementation="eager").to("cuda").eval()
        refs = []
        for seq, at in zip(ids, positions):
            x = torch.tensor([seq], device="cuda")
            refs.append(model(input_ids=x, use_cache=False).logits[0, at].bfloat16().cpu())
        torch.save({"model": args.model.name, "ids": ids, "positions": positions, "logits": refs}, args.reference)
        return
    from gb10infer import Engine
    from gb10infer.cache import Batch
    ref = torch.load(args.reference, map_location="cpu", weights_only=True)
    assert ref["model"] == args.model.name and ref["positions"] == positions and ref["ids"] == ids
    e = Engine(args.model, max_model_len=256, max_seqs=1, mtp_depth=0, cuda_graphs=False,
               extension=args.extension, fp8=args.fp8)
    rows = []
    try:
        for seq, at, gold in zip(ids, positions, ref["logits"]):
            slot = e.cache.acquire(len(seq))
            all_hidden = []
            for i in range(0, len(seq), 11):
                block = seq[i:i + 11]
                batch = Batch(e.cache, [(slot, i, len(block), False)])
                all_hidden.append(e.runner.forward(e._ids(block), batch))
            actual = e.runner.logits(torch.cat(all_hidden)[at]).float()
            gold = gold.to("cuda").float()
            cosine = torch.nn.functional.cosine_similarity(actual, gold)
            for j, position in enumerate(at):
                rows.append({"position": position, "cosine": cosine[j].item(),
                             "rmse": (actual[j] - gold[j]).square().mean().sqrt().item(),
                             "native_top1": actual[j].argmax().item(), "reference_top1": gold[j].argmax().item()})
            e.cache.release(slot)
        summary = {"positions": len(rows), "min_cosine": min(r["cosine"] for r in rows),
                   "top1_matches": sum(r["native_top1"] == r["reference_top1"] for r in rows)}
        args.output.write_text(json.dumps({"fp8": args.fp8, "summary": summary, "rows": rows}, indent=2) + "\n")
        print(summary)
        if summary["min_cosine"] < .99:
            raise AssertionError("teacher-forced logits deviated from the independent reference")
    finally:
        e.close()


if __name__ == "__main__":
    main()
