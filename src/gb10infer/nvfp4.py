"""NVFP4 projections using the quantization and GEMM ops in the GB10 image."""

import torch


def global_scale(x):
    # Max E4M3 block scale times max E2M1 magnitude. Zero blocks are valid.
    return x.abs().amax().float().clamp_min(1e-12).reshape(1) / (448 * 6)


def activation_factors(x, weight_scale):
    # Short draft batches can reduce the input and produce both GEMM arguments in one launch.
    if x.is_cuda and x.is_contiguous() and 0 < x.numel() <= 32768:
        from .nvfp4_decode import short_activation_factors
        return short_activation_factors(x, weight_scale)
    scale = global_scale(x)
    return scale.reciprocal().expand_as(weight_scale).contiguous(), scale * weight_scale


class NVFP4A4Weight:
    def __init__(self, weight, input_scale=None):
        from vllm import _custom_ops
        self.ops = _custom_ops
        self.scale = global_scale(weight)
        self.packed, self.block_scales = self.ops.scaled_fp4_quant(weight, self.scale.reciprocal(), backend="cutlass")
        self.fixed_scales = None
        if input_scale is not None:
            scale = torch.tensor([input_scale], dtype=torch.float32, device=weight.device)
            self.fixed_scales = (scale.reciprocal(), scale * self.scale)

    def linear(self, x):
        if self.fixed_scales is None:
            inverse, alpha = activation_factors(x, self.scale)
        else:
            inverse, alpha = self.fixed_scales
        packed, block_scales = self.ops.scaled_fp4_quant(x, inverse, backend="cutlass")
        return self.ops.cutlass_scaled_fp4_mm(packed, self.packed, block_scales, self.block_scales,
                                               alpha, x.dtype)


class NVFP4A16Weight:
    def __init__(self, weight):
        from vllm._custom_ops import scaled_fp4_quant
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            apply_fp4_marlin_linear, prepare_fp4_layer_for_marlin,
        )
        self.gemm = apply_fp4_marlin_linear
        self.output_size_per_partition, self.input_size_per_partition = weight.shape
        self.params_dtype = weight.dtype
        self.weight_global_scale = global_scale(weight)
        self.weight, self.weight_scale = scaled_fp4_quant(weight, self.weight_global_scale.reciprocal(),
                                                          is_sf_swizzled_layout=False)
        prepare_fp4_layer_for_marlin(self)

    def linear(self, x):
        return self.gemm(x, self.weight, self.weight_scale, self.weight_global_scale, self.workspace,
                         self.output_size_per_partition, self.input_size_per_partition)


MLP_WEIGHT_TYPES = {"w4a16": NVFP4A16Weight, "w4a4": NVFP4A4Weight}


@torch.inference_mode()
def pack_target_mlps(runner, mode, input_scales=None):
    pack = MLP_WEIGHT_TYPES[mode]
    if input_scales is not None and mode != "w4a4":
        raise ValueError("calibrated activation scales require W4A4")
    for i, layer in enumerate(runner.layers):
        for name in ("gate_up", "down"):
            weight = getattr(layer, name)
            packed = pack(weight) if input_scales is None else pack(weight, input_scales[f"layers.{i}.{name}"])
            setattr(layer, name, packed)
