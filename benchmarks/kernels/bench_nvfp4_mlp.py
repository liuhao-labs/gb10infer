"""Compare BF16, FP8 and NVFP4 on real target MLP weights with synthetic BF16 inputs."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

from bench_fp8_linear import graph_times
from gb10infer.model import FP8Weight, Weights, project
from gb10infer.nvfp4 import MLP_WEIGHT_TYPES


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=tuple(MLP_WEIGHT_TYPES), default=list(MLP_WEIGHT_TYPES))
    args = parser.parse_args()
    torch.manual_seed(512)
    cases = {}
    root = "model.language_model.layers.0.mlp."
    with ExitStack() as stack:
        weights = Weights(args.model, torch.device("cuda:0"), stack)
        for name, projections in (("gate_up", ("gate_proj", "up_proj")), ("down", ("down_proj",))):
            dense = weights.packed([root + p + ".weight" for p in projections])
            versions = {"bf16": dense, "fp8": FP8Weight(dense)}
            for mode in args.modes:
                versions[mode] = MLP_WEIGHT_TYPES[mode](dense)
            for rows in (1, 5, 8, 40, 256):
                x = torch.randn(rows, dense.shape[1], device=dense.device, dtype=dense.dtype)
                ref = project(x, dense).float()
                errors = {}
                for mode, weight in versions.items():
                    y = project(x, weight).float()
                    cosine = F.cosine_similarity(ref, y).min().item()
                    rel_l2 = ((y - ref).norm() / ref.norm()).item()
                    if not (cosine > 0.9 and rel_l2 < 0.4):
                        raise ValueError(f"{name}/{mode}/{rows}: cosine={cosine}, relative L2={rel_l2}")
                    errors[mode] = {"min_cosine": cosine, "relative_l2": rel_l2}
                methods = {k: (lambda w=w: project(x, w)) for k, w in versions.items()}
                times = graph_times(methods)
                medians = {k: statistics.median(t) for k, t in times.items()}
                cases[f"{name}/{rows}"] = {"shape_nk": list(dense.shape), "errors": errors,
                                            "rounds_ms": times, "median_ms": medians}
                print(name, rows, medians, flush=True)
    args.output.write_text(json.dumps({"model_revision": args.model.name, "seed": 512, "cases": cases}, indent=2) + "\n")


if __name__ == "__main__":
    main()
