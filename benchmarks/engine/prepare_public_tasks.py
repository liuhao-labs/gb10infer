"""Export the original prompt texts for the project's 64 public workload IDs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


MANIFEST = Path(__file__).with_name("workloads") / "public_tasks_64.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--with-references", action="store_true", help="include separate fields for offline quality scoring")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--proxy", help="HTTP proxy for fetching the pinned upstream files")
    location.add_argument("--source-dir", type=Path, help="read the three original files from this directory")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_bytes())
    opener = build_opener(ProxyHandler({"https": args.proxy} if args.proxy else {}))
    by_source = {}
    for name, source in manifest["sources"].items():
        filename = Path(source["path"]).name
        if args.source_dir:
            raw = (args.source_dir / filename).read_bytes()
        else:
            with opener.open(source["url"], timeout=60) as response:
                raw = response.read()
        if hashlib.sha256(raw).hexdigest() != source["file_sha256"]:
            raise ValueError(f"{name}: upstream file checksum differs from the manifest")
        lines = gzip.decompress(raw) if filename.endswith(".gz") else raw
        rows = (json.loads(line) for line in lines.splitlines())
        by_source[name] = {row[source["id_field"]]: row for row in rows}

    output = []
    for task in manifest["tasks"]:
        source = manifest["sources"][task["source"]]
        row = by_source[task["source"]][task["id"]]
        field = source["text_field"]
        prompt = row["turns"][0] if field == "turns[0]" else row[field]
        if hashlib.sha256(prompt.encode()).hexdigest() != task["input_sha256"]:
            raise ValueError(f"prompt checksum differs for {task['source']}/{task['id']}")
        exported = dict(task, format=source["format"], prompt=prompt)
        if args.with_references:
            if "reference" in row:
                exported["reference"] = row["reference"]
            if source["repository"] == "openai/human-eval":
                exported["evaluation"] = {key: row[key] for key in ("entry_point", "test")}
        output.append(json.dumps(exported, ensure_ascii=False))
    args.output.write_text("\n".join(output) + "\n")
    print(f"Wrote {len(output)} prompts to {args.output}")


if __name__ == "__main__":
    main()
