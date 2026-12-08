"""Measure full untruncated LongBench Chinese documents with the same offline engine interface."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from bench_config import add_engine_args, close_engine, load_engine
from bench_public import digest, make_interface, run

DATA_FILE = "data/multifieldqa_zh.jsonl"
DATA_SHA256 = "e5b4fd1a437c53c1c9e4e31eda7a259110b06d14be79c3ec455008c11fb9fab5"


def main():
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser(description=__doc__)
    add_engine_args(p, default_kv_gib=12)
    p.add_argument("--archive", type=Path, required=True, help="pinned LongBench data.zip")
    p.add_argument("--templates", type=Path, required=True, help="upstream dataset2prompt.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt_format = json.loads(args.templates.read_bytes())["multifieldqa_zh"]
    with ZipFile(args.archive) as archive:
        raw = archive.read(DATA_FILE)
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("unexpected LongBench MultiFieldQA-zh source checksum")
    tasks = []
    for line in raw.splitlines():
        row = json.loads(line)
        prompt = prompt_format.format(context=row["context"], input=row["input"])
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
        tasks.append({"key": row["_id"], "workload": "multifieldqa_zh", "ids": ids, "answers": row["answers"]})
    chosen = [min(tasks, key=lambda t: (abs(len(t["ids"]) - n), t["key"])) for n in (4096, 8192)]
    chosen.append(max(tasks, key=lambda t: (len(t["ids"]), t["key"])))
    engine, capacity = load_engine(args)
    records = []
    try:
        config = json.loads((args.model / "config.json").read_bytes())["text_config"]
        eos = sorted({tokenizer.eos_token_id, config["eos_token_id"]})
        api = make_interface(engine, args, eos)
        for t in chosen:
            if len(t["ids"]) + 64 > capacity:
                raise ValueError(f"{t['key']} exceeds the available context")
            # Warm the actual length and then measure two full runs, including the complete prefill.
            run(engine, args, api, [t], 1, 8, t["key"] + "-warm", eos)
            for rep in range(2):
                result = run(engine, args, api, [t], 1, 64, t["key"] + "-" + str(rep), eos)
                row = result["rows"][0]
                answer = tokenizer.decode(row["token_ids"], skip_special_tokens=True)
                records.append({"id": t["key"], "input_tokens": len(t["ids"]), "input_token_sha256": digest(t["ids"]),
                                "run": rep, "reference_answers": t["answers"], "generated": answer, **result})
                print(args.engine, len(t["ids"]), result["summary"]["median_ttft_s"], flush=True)
        args.output.write_text(json.dumps({"model_revision": args.model.name, "engine": args.engine, "mtp": args.mtp,
                                           "max_model_len": capacity, "kv_cache_gib": args.kv_cache_gib,
                                           "template_sha256": hashlib.sha256(args.templates.read_bytes()).hexdigest(),
                                           "source_sha256": DATA_SHA256, "runs": records}, ensure_ascii=False) + "\n")
    finally:
        close_engine(engine, args.engine)


if __name__ == "__main__":
    main()
