"""Route, quantize and combine short NVFP4 expert batches on GB10."""

from functools import lru_cache
from pathlib import Path
import warnings

import torch
import triton
import triton.language as tl

from .nvfp4_decode import pack_fp4_pair


@lru_cache(maxsize=1)
def load_verify_mm():
    import flashinfer
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

    cutlass = Path(flashinfer.__file__).parent / "data" / "cutlass"
    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file() or not is_ninja_available():
        return None
    if not (cutlass / "include/cutlass/gemm/collective/builders/sm120_blockscaled_mma_builder.inl").is_file():
        return None
    source = Path(__file__).parent / "backends/gb10/nvfp4_verify.cu"
    try:
        load(name="gb10_nvfp4_verify", sources=[str(source)], is_python_module=False,
             extra_include_paths=[str(cutlass / "include"), str(cutlass / "tools/util/include")],
             extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda",
                                "-gencode=arch=compute_121a,code=sm_121a"])
    except (OSError, RuntimeError) as exc:
        warnings.warn(f"GB10 NVFP4 verifier build failed, using the installed grouped GEMM: {exc}", stacklevel=2)
        return None
    return torch.ops.gb10infer.nvfp4_verify_mm


@triton.jit(do_not_specialize=["pairs"])
def _route(Ids, Offsets, ScaleOffsets, GateSizes, DownSizes, Sorted, Inverse, Active,
           pairs, BLOCK: tl.constexpr, EXPERTS: tl.constexpr,
           BINS: tl.constexpr, HIDDEN: tl.constexpr, INTER: tl.constexpr, COMPACT: tl.constexpr,
           FIRST: tl.constexpr):
    pair = tl.arange(0, BLOCK)
    expert = tl.load(Ids + pair, pair < pairs, other=EXPERTS).to(tl.int32)
    if FIRST >= 0:
        owned = (pair < pairs) & (expert >= FIRST) & (expert < FIRST + EXPERTS)
        expert = tl.where(owned, expert - FIRST, EXPERTS)
    # A unique key keeps the original token/rank recoverable after the expert sort.
    key = tl.sort(expert * BLOCK + pair, descending=False)
    tl.store(Sorted + pair, key, pair < pairs)
    tl.store(Inverse + key % BLOCK, pair, pair < pairs)

    e = tl.arange(0, BINS)
    valid = pair < pairs
    skipped = BLOCK - pairs
    if FIRST >= 0:
        valid = valid & (expert < EXPERTS)
        skipped = BLOCK - tl.sum(valid.to(tl.int32), 0)
    # Keep every histogram input in range, including remote assignments. Remove
    # those placeholders from bin zero before deriving offsets and active IDs.
    counts = tl.histogram(tl.where(valid, expert, 0), BINS)
    counts -= tl.where(e == 0, skipped, 0)
    padded = tl.cdiv(counts, 128) * 128
    tl.store(Offsets + e, tl.cumsum(counts, 0) - counts, e < EXPERTS)
    tl.store(ScaleOffsets + e, tl.cumsum(padded, 0) - padded, e < EXPERTS)
    if FIRST >= 0:
        tl.store(Offsets + EXPERTS, tl.sum(counts, 0))
    else:
        tl.store(Offsets + EXPERTS, pairs)
    tl.store(ScaleOffsets + EXPERTS, tl.sum(padded, 0))
    if COMPACT:
        live = counts > 0
        index = tl.cumsum(live.to(tl.int32), 0) - 1
        used = tl.sum(live.to(tl.int32), 0)
        tl.store(Active + index, e, live)
        tl.store(Active + e, -1, (e >= used) & (e < tl.minimum(pairs, EXPERTS)))
    else:
        tl.store(GateSizes + e * 3, counts, e < EXPERTS)
        tl.store(GateSizes + e * 3 + 1, 2 * INTER, e < EXPERTS)
        tl.store(GateSizes + e * 3 + 2, HIDDEN, e < EXPERTS)
        tl.store(DownSizes + e * 3, counts, e < EXPERTS)
        tl.store(DownSizes + e * 3 + 1, HIDDEN, e < EXPERTS)
        tl.store(DownSizes + e * 3 + 2, INTER, e < EXPERTS)


def verification_routes(ids, experts, hidden, intermediate, *, compact, first_expert=-1):
    pairs = ids.numel()
    offsets = ids.new_empty(experts + 1)
    scale_offsets = torch.empty_like(offsets)
    if compact:
        active = ids.new_empty(min(pairs, experts))
        gate_sizes = down_sizes = offsets  # Unused kernel arguments in this specialization.
    else:
        gate_sizes, down_sizes = ids.new_empty((2, experts, 3)).unbind()
        active = offsets
    sorted_pairs, inverse = ids.new_empty((2, pairs)).unbind()
    _route[(1,)](ids.contiguous(), offsets, scale_offsets, gate_sizes, down_sizes, sorted_pairs,
                 inverse, active, pairs, triton.next_power_of_2(pairs), experts, triton.next_power_of_2(experts),
                 hidden, intermediate, compact, first_expert)
    return offsets, scale_offsets, gate_sizes, down_sizes, sorted_pairs, inverse, active


@triton.jit
def _reciprocal_ftz(x):
    return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", constraints="=f,f",
                                     args=[x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _pack_group(X, Sorted, Offsets, ScaleOffsets, Factors, Q, Scales, WIDTH: tl.constexpr,
                KEY_STRIDE: tl.constexpr, TOP: tl.constexpr, ROUTED: tl.constexpr,
                GATED: tl.constexpr, ROW_STRIDE: tl.constexpr, COL_STRIDE: tl.constexpr,
                BLOCK: tl.constexpr, SHARD_SIZE: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    key = tl.load(Sorted + row)
    expert = key // KEY_STRIDE
    if SHARD_SIZE > 0:
        if expert >= SHARD_SIZE:
            return
    source = row if ROUTED else (key % KEY_STRIDE) // TOP
    col = tile * BLOCK + tl.arange(0, BLOCK)
    base = X + source * ROW_STRIDE
    x = tl.load(base + col * COL_STRIDE, col < WIDTH, other=0).to(tl.float32)
    if GATED:
        up = tl.load(base + (WIDTH + col) * COL_STRIDE, col < WIDTH, other=0).to(tl.float32)
        x = ((x / (1. + tl.exp(-x))) * up).to(tl.bfloat16).to(tl.float32)

    # Match vLLM's ModelOpt quantizer, including the E4M3 rounding and fast reciprocals.
    values = x.reshape(BLOCK // 16, 16)
    inverse = tl.load(Factors + expert)
    peak = tl.max(tl.abs(values), 1)
    scale = tl.minimum(inverse * (peak * (1. / 6.)), 448.).to(tl.float8e4nv)
    divisor = scale.to(tl.float32)
    values *= tl.where(divisor > 0, _reciprocal_ftz(divisor * _reciprocal_ftz(inverse)), 0.)[:, None]
    low, high = tl.split(values.reshape(BLOCK // 2, 2))
    byte = pack_fp4_pair(low, high)
    packed_col = tile * (BLOCK // 2) + tl.arange(0, BLOCK // 2)
    tl.store(Q + row * (WIDTH // 2) + packed_col, byte, packed_col < WIDTH // 2)

    # CUTLASS scale tiles are laid out as [M/128, K/64, 32, 4, 4].
    local_row = row - tl.load(Offsets + expert)
    block_col = tile * (BLOCK // 16) + tl.arange(0, BLOCK // 16)
    sf_base = tl.load(ScaleOffsets + expert) * (WIDTH // 16)
    tile_base = (local_row // 128 * (WIDTH // 64) + block_col // 4) * 512
    index = tile_base + local_row % 32 * 16 + local_row // 32 % 4 * 4 + block_col % 4
    tl.store(Scales + sf_base + index, scale, block_col < WIDTH // 16)


def pack_grouped_input(x, keys, offsets, scale_offsets, factors, width, top_k, scale_rows,
                       *, routed=False, gated=False, shard_size=0):
    pairs = len(keys)
    packed = torch.empty((pairs, width // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((scale_rows, width // 16), dtype=torch.float8_e4m3fn, device=x.device)
    block = min(256, triton.next_power_of_2(width))
    _pack_group[(pairs, triton.cdiv(width, block))](
        x, keys, offsets, scale_offsets, factors, packed, scales, width, triton.next_power_of_2(pairs),
        top_k, routed, gated, x.stride(0), x.stride(1), block, shard_size)
    return packed, scales


@triton.jit
def _combine(Routed, Prob, Inverse, Out, Offsets, HIDDEN: tl.constexpr, TOP: tl.constexpr,
             RANKS: tl.constexpr, PROW: tl.constexpr, PCOL: tl.constexpr, BLOCK: tl.constexpr,
             PARTIAL: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    rank = tl.arange(0, RANKS)
    source = tl.load(Inverse + row * TOP + rank, rank < TOP, other=0)
    valid = rank < TOP
    if PARTIAL:
        valid = valid & (source < tl.load(Offsets))
    weight = tl.load(Prob + row * PROW + rank * PCOL, rank < TOP, other=0).to(tl.bfloat16)
    x = tl.load(Routed + source[:, None] * HIDDEN + col[None, :],
                valid[:, None] & (col < HIDDEN)[None, :], other=0.)
    # Eager computes BF16 products and sums them with an FP32 accumulator.
    weighted = (x.to(tl.float32) * weight[:, None].to(tl.float32)).to(tl.bfloat16)
    tl.store(Out + row * HIDDEN + col, tl.sum(weighted.to(tl.float32), 0), col < HIDDEN)


def combine_expert_rows(routed, probabilities, inverse, *, local_end=None):
    rows, top_k = probabilities.shape
    hidden = routed.shape[1]
    out = routed.new_empty((rows, hidden), dtype=routed.dtype if local_end is None else torch.float32)
    _combine[(rows, triton.cdiv(hidden, 128))](
        routed, probabilities, inverse, out, inverse if local_end is None else local_end,
        hidden, top_k, triton.next_power_of_2(top_k),
        probabilities.stride(0), probabilities.stride(1), 128, local_end is not None)
    return out
