"""Export the frozen ShareGPT first-turn prompts for the single-request benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import ProxyHandler, Request, build_opener


MANIFEST = Path(__file__).with_name("workloads") / "sharegpt_1000.json"
LONG_MANIFEST = MANIFEST.with_name("sharegpt_long.json")
DEFAULT_TASKS = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gb10infer/sharegpt-v1/tasks.jsonl"
QUICK_COUNT = 8


def download_source(source, proxy):
    # Verify byte ranges before joining them. Large single transfers can end early.
    size, block = source["size_bytes"], 16 * 1024**2
    def read_range(start):
        end = min(start + block, size) - 1
        opener = build_opener(ProxyHandler({"https": proxy} if proxy else {}))
        for attempt in range(3):
            url = f"{source['url']}?offset={start}&attempt={attempt}"
            req = Request(url, headers={"Range": f"bytes={start}-{end}"})
            try:
                with opener.open(req, timeout=60) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise OSError(f"unexpected HTTP range at {start}")
                    data = response.read()
                if len(data) != end - start + 1:
                    raise OSError(f"incomplete HTTP range at {start}")
                return data
            except (OSError, IncompleteRead):
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        return b"".join(pool.map(read_range, range(0, size, block)))


def opening_prompts(records):
    for record in records:
        key, turns = record["id"], record["conversations"]
        # Later split segments can begin in the middle of a conversation.
        if not key.endswith("_0") or len(turns) < 2:
            continue
        user, reply = turns[:2]
        if user["from"] != "human" or reply["from"] != "gpt":
            continue
        if not user["value"].strip() or not reply["value"].strip():
            continue
        yield key, user["value"]


def select_openings(records, seed, count):
    ranked = [(hashlib.sha256(f"{seed}|{key}".encode()).digest(), key, prompt)
              for key, prompt in opening_prompts(records)]
    seen_text = set()
    selected = {}
    for _, key, prompt in sorted(ranked):
        normalized = prompt.strip().replace("\r\n", "\n")
        if key in selected or normalized in seen_text:
            continue
        selected[key] = prompt
        seen_text.add(normalized)
        if len(selected) == count:
            return selected
    raise ValueError(f"only {len(selected)} distinct first-turn prompts available")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    location = p.add_mutually_exclusive_group()
    location.add_argument("--source", type=Path, help="read the pinned original JSON array from disk")
    location.add_argument("--proxy", help="HTTP proxy for downloading the pinned original file")
    p.add_argument("--long-inputs", action="store_true", help="export the frozen long-context requests")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    manifest = json.loads((LONG_MANIFEST if args.long_inputs else MANIFEST).read_bytes())
    if args.output is None:
        args.output = DEFAULT_TASKS.with_name("long-inputs.jsonl") if args.long_inputs else DEFAULT_TASKS
    source = manifest["sources"]["sharegpt"]
    if args.source:
        raw = args.source.read_bytes()
    else:
        raw = download_source(source, args.proxy)
    if hashlib.sha256(raw).hexdigest() != source["file_sha256"]:
        raise ValueError("ShareGPT upstream checksum differs from the frozen revision")
    expected = manifest["tasks"]
    records = json.loads(raw)
    if args.long_inputs:
        wanted = {row["id"]: row["input_sha256"] for row in expected}
        prompts = {key: prompt for key, prompt in opening_prompts(records)
                   if key in wanted and hashlib.sha256(prompt.encode()).hexdigest() == wanted[key]}
        if prompts.keys() != wanted.keys():
            raise ValueError("missing frozen long ShareGPT prompt")
    else:
        selection = manifest["selection"]
        prompts = select_openings(records, selection["seed"], selection["size"])
        if list(prompts) != [row["id"] for row in expected]:
            raise ValueError("ShareGPT selection or order differs from the manifest")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "tasks.jsonl"
        with staged.open("w", encoding="utf-8") as out:
            for row in expected:
                prompt = prompts[row["id"]]
                if hashlib.sha256(prompt.encode()).hexdigest() != row["input_sha256"]:
                    raise ValueError(f"prompt changed for {row['id']}")
                out.write(json.dumps(dict(row, format="chat", prompt=prompt), ensure_ascii=False) + "\n")
        staged.replace(args.output)
    print(f"Wrote {len(expected)} frozen first-turn prompts to {args.output}")


if __name__ == "__main__":
    main()
