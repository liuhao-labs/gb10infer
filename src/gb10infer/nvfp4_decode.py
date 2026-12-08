"""Single-token routed NVFP4 projections for GB10 (SM121)."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["length"])
def _activation_factors(X, WScale, Inverse, Alpha, length, EXPERTS: tl.constexpr,
                        BLOCK: tl.constexpr, GROUP: tl.constexpr):
    i = tl.arange(0, BLOCK)
    x = tl.load(X + i, i < length, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0), 1.e-12) * (1. / (448 * 6))
    e = tl.program_id(0) * GROUP + tl.arange(0, GROUP)
    weight = tl.load(WScale + e, e < EXPERTS, other=0.)
    tl.store(Inverse + e, tl.div_rn(1., scale), e < EXPERTS)
    tl.store(Alpha + e, weight * scale, e < EXPERTS)


def short_activation_factors(x, weight_scale):
    experts = weight_scale.numel()
    inverse, alpha = weight_scale.new_empty((2, experts)).unbind()
    group = min(32, triton.next_power_of_2(experts))
    _activation_factors[(triton.cdiv(experts, group),)](
        x, weight_scale, inverse, alpha, x.numel(), experts, triton.next_power_of_2(x.numel()), group)
    return inverse, alpha


@triton.jit
def pack_fp4_pair(low, high):
    return tl.inline_asm_elementwise(
        "{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp, 0, 0, 0}; }",
        constraints="=r,f,f", args=[low, high], dtype=tl.uint32, is_pure=True, pack=1)


@triton.jit
def _pack(X, Ids, Inverse, Q, Scales, K: tl.constexpr, ROUTED: tl.constexpr, GATED: tl.constexpr,
          BLOCK: tl.constexpr):
    pair, tile = tl.program_id(0), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    base = pair * K * (2 if GATED else 1) if ROUTED else 0
    x = tl.load(X + base + col).to(tl.float32)
    if GATED:
        up = tl.load(X + base + K + col).to(tl.float32)
        x = (x * tl.sigmoid(x) * up).to(tl.bfloat16).to(tl.float32)
    values = x.reshape(BLOCK // 16, 16)
    inverse = tl.load(Inverse + tl.load(Ids + pair))
    scale = tl.minimum(tl.max(tl.abs(values), 1) * (inverse / 6.), 448.).to(tl.float8e4nv)
    divisor = scale.to(tl.float32)
    values *= tl.where(divisor > 0, inverse / divisor, 0.)[:, None]
    low, high = tl.split(values.reshape(BLOCK // 2, 2))
    packed = pack_fp4_pair(low, high)
    tl.store(Q + pair * (K // 2) + tile * (BLOCK // 2) + tl.arange(0, BLOCK // 2), packed)
    tl.store(Scales + pair * (K // 16) + tile * (BLOCK // 16) + tl.arange(0, BLOCK // 16), scale)


@triton.jit
def _gemv(Q, Scales, W, WScales, Ids, Alpha, Out, K: tl.constexpr, N: tl.constexpr, WARPS: tl.constexpr):
    tile, pair = tl.program_id(0), tl.program_id(1)
    expert = tl.load(Ids + pair)
    i = tl.arange(0, 32 * WARPS)
    lane, warp = i % 32, i // 32
    row = tile * 16 + lane // 4
    scale_row = row + (lane % 2) * 8
    weight = W.to(tl.pointer_type(tl.uint32)) + expert * (N * K // 8)
    weight_sf = WScales.to(tl.pointer_type(tl.uint32)) + expert * (N * K // 64)
    activation = Q.to(tl.pointer_type(tl.uint32)) + pair * (K // 8)
    activation_sf = Scales.to(tl.pointer_type(tl.uint32)) + pair * (K // 64)
    d0 = tl.full((32 * WARPS,), 0, tl.float32)
    d1, d2, d3 = d0, d0, d0
    for step in tl.static_range(K // (64 * WARPS)):
        k_tile = step * WARPS + warp
        col = k_tile * 8 + lane % 4
        # A is 16 weight rows. B replicates the same token across eight MMA columns.
        upper = weight + row * (K // 8) + col
        lower = upper + 8 * (K // 8)
        a0, a1 = tl.load(upper), tl.load(lower)
        a2, a3 = tl.load(upper + 4), tl.load(lower + 4)
        b0, b1 = tl.load(activation + col), tl.load(activation + col + 4)
        # Each word holds four E4M3 factors in the same 128-row layout as CUTLASS.
        sf_tile = scale_row // 128 * (K // 64) + k_tile
        sa = tl.load(weight_sf + (sf_tile * 32 + scale_row % 32) * 4 + scale_row % 128 // 32)
        sb = tl.load(activation_sf + k_tile)
        d0, d1, d2, d3 = tl.inline_asm_elementwise("""
            mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
            {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13}, {$14},{0,0}, {$15},{0,0};
            """, constraints="=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,r,r",
            args=[a0,a1,a2,a3,b0,b1,d0,d1,d2,d3,sa,sb], dtype=(tl.float32,) * 4, is_pure=True, pack=1)
    # One replica supplies the useful output column. Combine disjoint K tiles in FP32.
    lanes = tl.arange(0, 32)
    dest = Out + pair * N + tile * 16 + lanes // 4
    factor = tl.load(Alpha + expert)
    tl.store(dest, tl.sum(d0.reshape(WARPS, 32), 0) * factor, lanes % 4 == 0)
    tl.store(dest + 8, tl.sum(d2.reshape(WARPS, 32), 0) * factor, lanes % 4 == 0)


def project_one(x, ids, bank, inverse, alpha, *, routed=False, gated=False):
    _, rows, half_width = bank.weight.shape
    k, pairs = half_width * 2, ids.numel()
    q = torch.empty((pairs, half_width), device=x.device, dtype=torch.uint8)
    scales = torch.empty((pairs, k // 16), device=x.device, dtype=torch.float8_e4m3fn)
    _pack[(pairs, k // 256)](x, ids, inverse, q, scales, k, routed, gated, 256)
    out = x.new_empty((pairs, rows))
    warps = min(8, k // 64)
    _gemv[(rows // 16, pairs)](q, scales, bank.weight, bank.blocks, ids, alpha, out, k, rows, warps,
                               num_warps=warps)
    return out
