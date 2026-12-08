"""Calibrate NVFP4 activation scales on held-out ShareGPT requests for the two engines."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from bench_public import select_tasks, tokenize_tasks
from gb10infer import Engine, SamplingParams
from gb10infer import model as backend
from prepare_sharegpt import MANIFEST, QUICK_COUNT


def read_input_scales(path, model_revision):
    data = json.loads(path.read_bytes())
    scales = data["input_scales"]
    expected = {f"layers.{i}.{name}" for i in range(32) for name in ("gate_up", "down")}
    if data["model_revision"] != model_revision or scales.keys() != expected:
        raise ValueError("calibration and model projections differ")
    if any(not math.isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError("invalid activation scales")
    return scales


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--extension", type=Path)
    p.add_argument("--tasks", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    rows, _ = select_tasks(args.tasks, QUICK_COUNT + 32)
    if any(r["workload"] != "sharegpt" for r in rows):
        p.error("use the frozen daily ShareGPT corpus")
    tasks, _, _ = tokenize_tasks(rows[QUICK_COUNT:], args.model)
    count = 16
    max_len = max(len(t["ids"]) for t in tasks) + count
    engine = Engine(args.model, extension=args.extension, mtp_depth=0, cuda_graphs=False,
                    max_model_len=max_len, max_seqs=8, token_budget=512, chunk_size=256)
    try:
        maxima = {}
        names = {}
        for i, layer in enumerate(engine.runner.layers):
            for name in ("gate_up", "down"):
                key = f"layers.{i}.{name}"
                names[id(getattr(layer, name))] = key
                maxima[key] = torch.zeros((), device=engine.device, dtype=torch.float32)
        project = backend.project

        def observe(x, weight):
            name = names.get(id(weight))
            if name is not None:
                previous = maxima[name]
                torch.maximum(previous, x.abs().amax().float(), out=previous)
            return project(x, weight)

        with patch.object(backend, "project", observe):
            outputs = engine.generate([t["ids"] for t in tasks], SamplingParams(max_new_tokens=count))
        scales = {k: v.item() / (448 * 6) for k, v in maxima.items()}
        if len(scales) != 64 or any(not 0 < s < float("inf") for s in scales.values()):
            raise ValueError("invalid target MLP calibration scales")
        record = {"model_revision": args.model.name, "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                  "requests": [t["key"] for t in tasks], "max_new_tokens": count,
                  "generated_tokens": [len(x) for x in outputs], "input_scales": scales}
        args.output.write_text(json.dumps(record, indent=2) + "\n")
        print(f"Calibrated {len(scales)} projections on {len(tasks)} requests")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
