"""ModelOpt E2M1 expert weights and block-scaled FP4 grouped GEMMs on GB10."""

import torch
from vllm import _custom_ops as cuda
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale

from . import ops
from .nvfp4 import activation_factors, global_scale
from .nvfp4_decode import project_one
from .nvfp4_routing import combine_expert_rows, load_verify_mm, pack_grouped_input, verification_routes


class ExpertProjection:
    def __init__(self, device, experts, rows, width):
        self.weight = torch.empty((experts, rows, width // 2), dtype=torch.uint8, device=device)
        self.blocks = torch.empty((experts, rows, width // 16), dtype=torch.float8_e4m3fn, device=device)
        self.scale = torch.empty(experts, dtype=torch.float32, device=device)
        self.input_inverse = self.alpha = None

    @classmethod
    def from_modelopt(cls, reader, prefix, names, rows, width, expert_ids=range(256)):
        bank = cls(reader.device, len(expert_ids), rows * len(names), width)
        scales = []
        for start in range(0, len(expert_ids), 8):
            weights, blocks = [], []
            for expert in expert_ids[start:start + 8]:
                paths = [f"{prefix}experts.{expert}.{name}." for name in names]
                for path in paths:
                    w, s = reader.tensor(path + "weight"), reader.tensor(path + "weight_scale")
                    if (w.dtype != torch.uint8 or w.shape != (rows, width // 2)
                            or s.dtype != torch.float8_e4m3fn or s.shape != (rows, width // 16)):
                        raise ValueError(f"invalid ModelOpt NVFP4 weight or block scale at {path}")
                    weights.append(w)
                    blocks.append(s)
                    scales.append(torch.stack([reader.tensor(path + key).reshape(())
                                               for key in ("weight_scale_2", "input_scale")]))
            dest = slice(start, start + 8)
            bank.weight[dest].copy_(torch.stack(weights).reshape_as(bank.weight[dest]))
            raw = torch.stack(blocks).reshape_as(bank.blocks[dest]).to(reader.device)
            bank.blocks[dest].copy_(swizzle_blockscale(raw))
        scales = torch.stack(scales).reshape(len(expert_ids), len(names), 2)
        if (scales.dtype != torch.float32 or not torch.isfinite(scales).all() or not (scales > 0).all()
                or not torch.equal(scales, scales[:, :1].expand_as(scales))):
            raise ValueError(f"invalid or unpaired gate/up NVFP4 global scales at {prefix}{names}")
        bank.scale, act = scales[:, 0].T.contiguous().to(reader.device).unbind()
        bank.input_inverse, bank.alpha = act.reciprocal(), act * bank.scale
        return bank

    @classmethod
    def from_bf16(cls, weight, device):
        if weight.dtype != torch.bfloat16 or weight.ndim != 3:
            raise ValueError("expected fused BF16 MTP experts")
        bank = cls(device, *weight.shape)
        for i in range(len(weight)):
            # Keep the source file mapped and stage only one expert on the device.
            w = weight[i].to(device)
            scale = global_scale(w)
            packed, blocks = cuda.scaled_fp4_quant(w, scale.reciprocal(), backend="cutlass")
            bank.weight[i].copy_(packed)
            bank.blocks[i].copy_(blocks.view_as(bank.blocks[i]))
            bank.scale[i].copy_(scale[0])
        return bank

    def activation_scales(self, x):
        if self.alpha is not None:
            return self.input_inverse, self.alpha
        # The BF16 draft bank has no calibration. Use the live BF16 input for
        # the outer factor; the quantizer computes an E4M3 factor every 16 values.
        return activation_factors(x, self.scale)


def _quantize(x, inverse, offsets, scale_offsets, scale_rows, *, swiglu=False):
    width = x.shape[1] // 2 if swiglu else x.shape[1]
    packed = torch.empty((len(x), width // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty((scale_rows, width // 64), device=x.device, dtype=torch.int32)
    op = (torch.ops._C.silu_and_mul_scaled_fp4_experts_quant if swiglu
          else torch.ops._C.scaled_fp4_experts_quant)
    op(packed, scales, x, inverse, offsets, scale_offsets)
    return packed, scales.view(torch.float8_e4m3fn)


class NVFP4Experts:
    verify_mm = None

    def __init__(self, reader, prefix, *, draft=False):
        self.verify_mm = load_verify_mm()
        if draft:
            gate_up = reader.tensor(prefix + "experts.gate_up_proj")
            down = reader.tensor(prefix + "experts.down_proj")
            if gate_up.shape != (256, 1024, 2048) or down.shape != (256, 2048, 512):
                raise ValueError("unsupported Qwen4 MTP expert dimensions")
            self.gate_up = ExpertProjection.from_bf16(gate_up, reader.device)
            self.down = ExpertProjection.from_bf16(down, reader.device)
        else:
            self._load_target(reader, prefix, range(256))

    def _load_target(self, reader, prefix, expert_ids):
        self.gate_up = ExpertProjection.from_modelopt(reader, prefix, ("gate_proj", "up_proj"), 512, 2048, expert_ids)
        self.down = ExpertProjection.from_modelopt(reader, prefix, ("down_proj",), 2048, 512, expert_ids)

    def __call__(self, x, probabilities, ids):
        if 1 < len(x) <= 64:
            return self._verify(x, probabilities, ids)
        if len(x) == 1:
            gate_up = project_one(x, ids, self.gate_up, *self.gate_up.activation_scales(x))
            fused = self.down.alpha is not None
            mid = gate_up if fused else ops.swiglu(gate_up)
            outputs = project_one(mid, ids, self.down, *self.down.activation_scales(mid),
                                  routed=True, gated=fused)
        else:
            outputs = self._grouped(x, ids)
        outputs = outputs.view(len(x), ids.shape[1], x.shape[1])
        return (outputs * probabilities.to(x.dtype).unsqueeze(-1)).sum(dim=1)

    def _verify(self, x, probabilities, ids, *, first_expert=-1):
        experts, hidden, half_intermediate = self.down.weight.shape
        intermediate, top_k = half_intermediate * 2, ids.shape[1]
        compact = self.verify_mm is not None
        offsets, scale_offsets, gate_sizes, down_sizes, keys, inverse, active = verification_routes(
            ids, experts, hidden, intermediate, compact=compact, first_expert=first_expert)
        pairs = ids.numel()
        scale_rows = (pairs + 127 * min(pairs, experts)) // 128 * 128

        def project(values, bank, sizes, width, *, routed=False, gated=False):
            factors, alpha = bank.activation_scales(values)
            packed, scales = pack_grouped_input(values, keys, offsets, scale_offsets, factors, width, top_k,
                                                scale_rows, routed=routed, gated=gated,
                                                shard_size=experts if first_expert >= 0 else 0)
            if compact:
                return self.verify_mm(packed, bank.weight, scales, bank.blocks, alpha, active, offsets, scale_offsets)
            out = x.new_empty((pairs, bank.weight.shape[1]))
            cuda.cutlass_fp4_moe_mm(out, packed, bank.weight, scales, bank.blocks, alpha, sizes,
                                   offsets[:-1], scale_offsets[:-1])
            return out

        gate_up = project(x, self.gate_up, gate_sizes, hidden)
        gated = self.down.alpha is not None
        mid = gate_up if gated else ops.swiglu(gate_up)
        outputs = project(mid, self.down, down_sizes, intermediate, routed=True, gated=gated)
        return combine_expert_rows(outputs, probabilities, inverse,
                                   local_end=offsets[-1:] if first_expert >= 0 else None)

    def _grouped(self, x, ids):
        experts, hidden, half_intermediate = self.down.weight.shape
        intermediate, pairs = half_intermediate * 2, ids.numel()
        offsets = ids.new_empty(experts + 1)
        scale_offsets = torch.empty_like(offsets)
        sizes1, sizes2 = ids.new_empty((2, experts, 3)).unbind()
        src, dst = ids.new_empty((2, pairs)).unbind()
        cuda.get_cutlass_moe_mm_data(ids, offsets, sizes1, sizes2, src, dst,
                                     experts, intermediate, hidden, scale_offsets, is_gated=True)
        # CUTLASS pads each nonempty expert's activation scale matrix to 128 rows.
        scale_rows = (pairs + 127 * min(pairs, experts)) // 128 * 128
        x_routed = cuda.shuffle_rows(x, src)
        inverse, alpha = self.gate_up.activation_scales(x)
        q, scales = _quantize(x_routed, inverse, offsets, scale_offsets, scale_rows)
        gate_up = x.new_empty((pairs, 2 * intermediate))
        cuda.cutlass_fp4_moe_mm(gate_up, q, self.gate_up.weight, scales, self.gate_up.blocks,
                                alpha, sizes1, offsets[:-1], scale_offsets[:-1])
        fused = self.down.alpha is not None
        mid = gate_up if fused else ops.swiglu(gate_up)
        inverse, alpha = self.down.activation_scales(mid)
        q, scales = _quantize(mid, inverse, offsets, scale_offsets, scale_rows, swiglu=fused)
        routed = x.new_empty((pairs, hidden))
        cuda.cutlass_fp4_moe_mm(routed, q, self.down.weight, scales, self.down.blocks,
                                alpha, sizes2, offsets[:-1], scale_offsets[:-1])
        return cuda.shuffle_rows(routed, dst)


class NVFP4ExpertShard(NVFP4Experts):
    """One of two Qwen4 target expert banks. Sum both FP32 contributions before casting to BF16."""

    def __init__(self, reader, prefix, rank):
        if type(rank) is not int or rank not in (0, 1):
            raise ValueError("two expert ranks required")
        self.first_expert = 128 * rank
        self.verify_mm = load_verify_mm()
        self._load_target(reader, prefix, range(self.first_expert, self.first_expert + 128))

    def __call__(self, x, probabilities, ids):
        if (x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.bfloat16 or not 0 < len(x) <= 64
                or ids.shape != (len(x), 8) or probabilities.shape != ids.shape):
            raise ValueError("expected 1..64 Qwen4 verification rows and eight global expert IDs per row")
        return self._verify(x, probabilities, ids, first_expert=self.first_expert)
