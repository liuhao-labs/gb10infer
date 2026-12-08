"""Export installed architecture and operator source for the editor without GPU, weights or evaluation data."""
from importlib import metadata
import json
from pathlib import Path
import sys


def main():
    config = json.load(sys.stdin)
    names = {str(c["model_type"]).removesuffix("_text") for c in (config, config.get("text_config", {})) if "model_type" in c}
    versions = {}
    files = []
    out = Path("/prior-art")
    for package in ("transformers", "vllm", "torch", "triton", "tokenizers"):
        try:
            dist = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            continue
        versions[package] = dist.version
        if package not in ("transformers", "vllm"):
            continue
        for entry in dist.files or []:
            path = Path(entry)
            if path.suffix != ".py" or path.parts[0] != package or ".." in path.parts:
                continue
            model = any(n in path.parts or path.stem == n or path.stem.startswith(n+"_") for n in names)
            common = package == "vllm" and (path.stem in ("activation", "layernorm", "layer_norm")
                                            or "rotary_embedding" in path.parts)
            if not ((model and "models" in path.parts) or common):
                continue
            src = Path(dist.locate_file(entry))
            if src.is_file():
                dst = out / path
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src.read_bytes())
                files.append(str(path))
    print(json.dumps({"versions": versions, "files": sorted(files)}))


if __name__ == "__main__":
    main()
