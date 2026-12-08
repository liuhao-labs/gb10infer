"""Export two stock vLLM ModelOpt mixed-precision checkpoints with identical target-MLP bytes."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from vllm._custom_ops import scaled_fp4_quant

from calibrate_mlp_nvfp4 import read_input_scales
from gb10infer.nvfp4 import global_scale


@torch.inference_mode()
def export(source, calibration, stage):
    config = json.loads((source / "config.json").read_bytes())
    index = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
    if config["text_config"]["num_hidden_layers"] != 32 or "quantization_config" in config:
        raise ValueError("expected the original 32-layer BF16 checkpoint")
    scales = read_input_scales(calibration, source.name)
    directories = {mode: stage / mode / source.name for mode in ("w4a16", "w4a4")}
    for dest in directories.values():
        dest.mkdir(parents=True)
        for p in source.iterdir():
            if p.is_file() and p.name not in ("config.json", "model.safetensors.index.json") and p.suffix != ".safetensors":
                shutil.copyfile(p, dest / p.name)

    target = {f"model.language_model.layers.{i}.mlp.{p}_proj" for i in range(32) for p in ("gate", "up", "down")}
    assert all(k + ".weight" in index for k in target)
    out_index = {}
    total_bytes = 0

    def write(shard_name, tensors):
        nonlocal total_bytes
        if out_index.keys() & tensors.keys():
            raise ValueError("duplicate output tensor")
        dest = directories["w4a16"] / shard_name
        save_file(tensors, str(dest), metadata={"format": "pt"})
        os.link(dest, directories["w4a4"] / shard_name)
        out_index.update(dict.fromkeys(tensors, shard_name))
        total_bytes += sum(t.numel() * t.element_size() for t in tensors.values())

    with ExitStack() as stack:
        shards = {name: stack.enter_context(safe_open(str(source / name), framework="pt", device="cpu"))
                  for name in sorted(set(index.values()))}
        for i, handle in enumerate(shards.values()):
            tensors = {k: handle.get_tensor(k) for k in handle.keys() if k.removesuffix(".weight") not in target}
            if tensors:
                write(f"base-{i:02}.safetensors", tensors)
            del tensors
        for i in range(32):
            tensors = {}
            for fused_name, projections in (("gate_up", ("gate", "up")), ("down", ("down",))):
                names = [f"model.language_model.layers.{i}.mlp.{name}_proj" for name in projections]
                originals = [shards[index[n + ".weight"]].get_tensor(n + ".weight").cuda() for n in names]
                if any(w.dtype != torch.bfloat16 for w in originals):
                    raise ValueError(f"expected BF16 at {names}")
                dense = torch.cat(originals) if len(originals) > 1 else originals[0]
                scale = global_scale(dense)
                packed, blocks = scaled_fp4_quant(dense, scale.reciprocal(), is_sf_swizzled_layout=False)
                row_counts = [w.shape[0] for w in originals]
                act_scale = scales[f"layers.{i}.{fused_name}"]
                for n, q, b in zip(names, packed.split(row_counts), blocks.split(row_counts), strict=True):
                    tensors[n + ".weight"] = q.cpu()
                    tensors[n + ".weight_scale"] = b.cpu()
                    tensors[n + ".weight_scale_2"] = scale.cpu()
                    tensors[n + ".input_scale"] = torch.tensor([act_scale], dtype=torch.float32)
            write(f"mlp-{i:02}.safetensors", tensors)
    if not set(index).issubset(out_index) or len(out_index) != len(index) + 3 * len(target):
        raise ValueError("incomplete mixed-precision checkpoint")
    mapping = {"metadata": {"total_size": total_bytes}, "weight_map": out_index}
    for mode, dest in directories.items():
        algo = "W4A16_NVFP4" if mode == "w4a16" else "NVFP4"
        scheme = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "group_size": 16,
                  "quantized_layers": {n: {"quant_algo": algo, "group_size": 16} for n in sorted(target)}}
        (dest / "config.json").write_text(json.dumps({**config, "quantization_config": scheme}, indent=2) + "\n")
        (dest / "model.safetensors.index.json").write_text(json.dumps(mapping, indent=2) + "\n")
        meta = {"mode": mode, "source_revision": source.name, "target_layers": 32,
                "calibration_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest()}
        (dest / "gb10_mlp_nvfp4.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("--output must be a new directory")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as temp:
        stage = Path(temp) / "checkpoints"
        export(a.model, a.calibration, stage)
        stage.rename(a.output)
    print(f"Both formats share the same safetensors files in {a.output}")


if __name__ == "__main__":
    main()
