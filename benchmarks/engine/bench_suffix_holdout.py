"""Alternate MTP with and without suffix guesses on eight prompts outside public64."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from bench_config import add_engine_args, load_engine
from bench_public import digest, make_interface, run
from prepare_public_tasks import MANIFEST


def holdout(source_dir, tokenizer):
    manifest = json.loads(MANIFEST.read_bytes())
    seen = {task["input_sha256"] for task in manifest["tasks"]}
    fixed_ids = {(t["source"], t["id"]) for t in manifest["tasks"]}
    picks = {}
    for name, spec in manifest["sources"].items():
        path = source_dir / Path(spec["path"]).name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["file_sha256"]:
            raise ValueError(f"unexpected source data: {path}")
        data = gzip.decompress(raw) if path.suffix == ".gz" else raw
        for line in data.splitlines():
            row = json.loads(line)
            rid = row[spec["id_field"]]
            prompt = row["turns"][0] if spec["text_field"] == "turns[0]" else row[spec["text_field"]]
            if (name, rid) in fixed_ids or hashlib.sha256(prompt.encode()).hexdigest() in seen:
                continue
            if name == "spec_bench":
                category = row["category"]
                if category not in ("translation", "summarization", "qa", "math_reasoning", "rag"):
                    category = "mt_bench_first_turn"
            else:
                category = {"human_eval": "code_completion", "alignbench": "chinese_instruction"}[name]
            key = f"{name}/{rid}"
            rank = hashlib.sha256(f"gb10-single-suffix-v1|{key}".encode()).digest()
            if category not in picks or rank < picks[category][0]:
                picks[category] = (rank, key, prompt, spec["format"])
    if len(picks) != 8:
        raise ValueError("expected one new prompt from each of the eight categories")
    tasks = []
    for category, (_, key, prompt, fmt) in sorted(picks.items()):
        if fmt == "chat":
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        tasks.append({"key": key, "workload": category, "ids": ids})
    return tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_engine_args(p, default_kv_gib=12)
    p.add_argument("--source-dir", type=Path, required=True, help="three pinned original files used by public64")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-output", type=int, default=192)
    p.add_argument("--pairs", type=int, default=4)
    a = p.parse_args()
    if a.engine != "native" or not a.mtp or not a.suffix_draft_tokens or a.pairs < 1 or a.max_output < 1:
        p.error("requires native MTP with a suffix budget, positive pair count and output budget")
    engine, capacity = load_engine(a)
    try:
        tasks = holdout(a.source_dir, engine.tokenizer)
        eos = sorted(engine.runner.eos)
        interface = make_interface(engine, a, eos)
        modes = (0, a.suffix_draft_tokens)
        results = {"model_revision": a.model.name, "capacity": capacity, "mtp": a.mtp, "fp8": a.fp8,
                   "draft_vocab_prefix": a.draft_vocab_prefix, "defer_gdn": a.defer_gdn, "max_output": a.max_output,
                   "input_token_hashes": {t["key"]: digest(t["ids"]) for t in tasks}, "runs": []}
        gold = {}
        for mode in modes:
            engine.suffix_draft_tokens = mode
            warm = run(engine, a, interface, tasks, 1, a.max_output, f"warm-{mode}", eos)
            gold[mode] = {row["key"]: row["token_ids"] for row in warm["rows"]}
        for pair in range(a.pairs):
            for mode in (modes if pair % 2 == 0 else reversed(modes)):
                engine.suffix_draft_tokens = mode
                sample = run(engine, a, interface, tasks, 1, a.max_output, f"pair-{pair}-tail-{mode}", eos)
                if {r["key"]: r["token_ids"] for r in sample["rows"]} != gold[mode]:
                    raise ValueError(f"non-repeatable generation in {sample['label']}")
                sample.update(pair=pair, suffix_draft_tokens=mode)
                results["runs"].append(sample)
                print(sample["label"], sample["summary"], flush=True)
    finally:
        engine.close()
    a.output.write_text(json.dumps(results, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
