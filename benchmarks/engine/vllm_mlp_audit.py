"""Inspect the loaded target and drafter before timing a stock vLLM ModelOpt checkpoint."""

from collections import Counter
import re


def inspect_mlp_worker(worker, mode, has_draft):
    import torch

    method = {"w4a16": "ModelOptNvFp4W4A16LinearMethod", "w4a4": "ModelOptNvFp4LinearMethod"}[mode]
    target = worker.model_runner.get_model()
    seen = set()
    kernels = Counter()
    for name, mod in target.named_modules():
        quant = getattr(mod, "quant_method", None)
        algorithm = type(quant).__name__
        if not algorithm.startswith("ModelOptNvFp4"):
            continue
        m = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.(gate_up_proj|down_proj)$", name)
        if not m or algorithm != method:
            raise ValueError(f"unexpected quantized target module: {name} {algorithm}")
        key = (int(m[1]), m[2])
        if key in seen:
            raise ValueError(f"duplicate projection: {name}")
        seen.add(key)
        kernel = type(quant.kernel).__name__
        if mode == "w4a16" and ("Marlin" not in kernel or mod.weight.dtype != torch.int32):
            raise ValueError(f"unexpected W4A16 kernel or weights: {kernel} {mod.weight.dtype}")
        if mode == "w4a4" and ("Marlin" in kernel or "Emulation" in kernel or mod.weight.dtype != torch.uint8):
            raise ValueError(f"unexpected W4A4 kernel or weights: {kernel} {mod.weight.dtype}")
        kernels[kernel] += 1
    expected = {(i, n) for i in range(32) for n in ("gate_up_proj", "down_proj")}
    if seen != expected:
        raise ValueError(f"missing target projections: {sorted(expected - seen)}")
    mtp = []
    if has_draft:
        for n, mod in worker.model_runner.drafter.model.named_modules():
            if type(getattr(mod, "quant_method", None)).__name__.startswith("ModelOptNvFp4"):
                raise ValueError(f"unexpected NVFP4 drafter projection: {n}")
            if n.endswith((".mlp.gate_up_proj", ".mlp.down_proj")):
                if mod.weight.dtype != torch.bfloat16:
                    raise ValueError(f"unexpected drafter dtype: {n} {mod.weight.dtype}")
                mtp.append(n)
        if len(mtp) != 2:
            raise ValueError(f"expected two BF16 drafter MLP projections, found {mtp}")
    return {"target_method": method, "target_kernels": dict(kernels), "draft_bf16_mlp": mtp}
