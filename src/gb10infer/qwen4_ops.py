"""Four-stream residuals, PLE convolution and Qwen Sparse Attention on paged KV."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import ops
from .cache import PAGE
from .model import project


@triton.jit
def _branch_norm(X, W, Y, BRANCHES: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    x = tl.load(X + row * 2048 + col).to(tl.float32)
    w = tl.load(W + (row % BRANCHES) * 2048 + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 2048. + 1.e-6)
    tl.store(Y + row * 2048 + col, (x * inv) * (1. + w))


def branch_norm(x, weight):
    x = x.contiguous()
    out = torch.empty_like(x)
    _branch_norm[(x.numel() // 2048,)](x, weight, out, weight.numel() // 2048)
    return out


@triton.jit
def _branch_norm_half(X, W, Y, RANK: tl.constexpr):
    row = tl.program_id(0)
    b = tl.program_id(1)
    col = tl.arange(0, 2048)
    gb = RANK * 2 + b
    x = tl.load(X + (row * 4 + gb) * 2048 + col).to(tl.float32)
    w = tl.load(W + gb * 2048 + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 2048. + 1.e-6)
    tl.store(Y + (row * 2 + b) * 2048 + col, (x * inv) * (1. + w))


@triton.jit
def _branch_norm_split(X, W, Y0, Y1):
    row = tl.program_id(0)
    b = tl.program_id(1)
    col = tl.arange(0, 2048)
    x = tl.load(X + (row * 4 + b) * 2048 + col).to(tl.float32)
    w = tl.load(W + b * 2048 + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 2048. + 1.e-6)
    y = (x * inv) * (1. + w)
    if b < 2:
        tl.store(Y0 + (row * 2 + b) * 2048 + col, y)
    else:
        tl.store(Y1 + (row * 2 + (b - 2)) * 2048 + col, y)


def branch_norm_half(x, weight, rank):
    x = x.contiguous()
    out = x.new_empty((len(x), 4096))
    _branch_norm_half[(len(x), 2)](x, weight, out, rank)
    return out


def branch_norm_split(x, weight):
    x = x.contiguous()
    y0 = x.new_empty((len(x), 4096))
    y1 = x.new_empty((len(x), 4096))
    _branch_norm_split[(len(x), 4)](x, weight, y0, y1)
    return y0, y1


@triton.jit
def _mix_streams(Gates, Norm, Out):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * 256 + tl.arange(0, 256)
    idx = row * 8192 + tl.arange(0, 4)[:, None] * 2048 + col[None, :]
    gain = tl.sigmoid(tl.load(Gates + idx).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    gated = (gain * tl.load(Norm + idx).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * 2048 + col, tl.sum(gated, 0) * .25)


@triton.jit
def _mix_streams_half(Gates, Norm, Out):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * 256 + tl.arange(0, 256)
    idx = row * 4096 + tl.arange(0, 2)[:, None] * 2048 + col[None, :]
    gain = tl.sigmoid(tl.load(Gates + idx).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    gated = (gain * tl.load(Norm + idx).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * 2048 + col, tl.sum(gated, 0) * .25)


@triton.jit
def _mix_streams_split(Gates, Norm0, Norm1, Out):
    row, tile = tl.program_id(0), tl.program_id(1)
    col = tile * 256 + tl.arange(0, 256)
    idx_g0 = row * 8192 + tl.arange(0, 2)[:, None] * 2048 + col[None, :]
    idx_g1 = row * 8192 + (tl.arange(0, 2) + 2)[:, None] * 2048 + col[None, :]
    idx_n = row * 4096 + tl.arange(0, 2)[:, None] * 2048 + col[None, :]
    g0 = tl.sigmoid(tl.load(Gates + idx_g0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    g1 = tl.sigmoid(tl.load(Gates + idx_g1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    s0 = (g0 * tl.load(Norm0 + idx_n).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    s1 = (g1 * tl.load(Norm1 + idx_n).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * 2048 + col, (tl.sum(s0, 0) + tl.sum(s1, 0)) * .25)


@triton.jit
def _prepare_mix(Low, Activation, Injection, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 256)
    x = (tl.load(Low + row * WIDTH + col).to(tl.float32) * .25).to(tl.bfloat16).to(tl.float32)
    tl.store(Activation + row * 256 + col, x / (1. + tl.exp(-x)))
    if WIDTH == 260:
        branch = tl.arange(0, 4)
        x = (tl.load(Low + row * WIDTH + 256 + branch).to(tl.float32) * .25).to(tl.bfloat16).to(tl.float32)
        gain = tl.sigmoid(x).to(tl.bfloat16).to(tl.float32)
        tl.store(Injection + row * 4 + branch, 2. * gain)


@triton.jit
def _combine_streams(Streams, Output, Injection, Next, BLOCK: tl.constexpr):
    line = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    residual = tl.load(Streams + line * 2048 + col).to(tl.float32)
    output = tl.load(Output + (line // 4) * 2048 + col).to(tl.float32)
    gain = tl.load(Injection + line).to(tl.float32)
    # The original residual add consumes the rounded BF16 product.
    update = (output * gain).to(tl.bfloat16).to(tl.float32)
    tl.store(Next + line * 2048 + col, residual + update)


class Qwen4HCDown:
    """Quantize the 256-row HC down projection to NVFP4A16 while keeping the 4-row injection gate in BF16."""

    def __init__(self, down_weight, inject_weight=None):
        from .nvfp4 import NVFP4A16Weight

        self.main = NVFP4A16Weight(down_weight)
        self.inject = inject_weight

    def linear(self, x):
        out = self.main.linear(x)
        if self.inject is None:
            return out
        return torch.cat((out, project(x, self.inject)), dim=-1)


class HyperConnection:
    def __init__(self, weights, prefix, *, inject=True, parallel=None, quantize_w4a16=False):
        self.norm = weights.get(prefix + "hc_norm.weight")
        self.parallel = parallel
        self.inject = inject
        paths = [prefix + "input_mix_weight_down.weight"]
        if inject:
            paths.append(prefix + "block_inject_weight.weight")
        if quantize_w4a16:
            from .nvfp4 import NVFP4A16Weight

            down_w = weights.get(paths[0])
            inj_w = weights.get(paths[1]) if inject else None
            self.down = Qwen4HCDown(down_w, inj_w)
            self.up = NVFP4A16Weight(weights.get(prefix + "input_mix_weight_up.weight"))
            self.use_tp2 = False
        elif parallel is not None and parallel.hc_tp2:
            r = parallel.rank
            cols = slice(4096 * r, 4096 * (r + 1))
            parts = [weights.tensor(p)[:, cols].contiguous() for p in paths]
            self.down = torch.cat(parts, dim=0).to(weights.device)
            self.up = weights.get(prefix + "input_mix_weight_up.weight")
            self.use_tp2 = True
        else:
            self.down = weights.packed(paths)
            self.up = weights.get(prefix + "input_mix_weight_up.weight")
            self.use_tp2 = False

    def mix_pre_normed(self, norm0, norm1):
        r = self.parallel.rank
        low_partial = project(norm0 if r == 0 else norm1, self.down)
        activation, injection = self.parallel.all_reduce_bf16_prepare_mix(low_partial, self.inject)
        gates = project(activation, self.up)
        mixed = norm0.new_empty((len(norm0), 2048))
        _mix_streams_split[(len(norm0), 8)](gates, norm0, norm1, mixed)
        return mixed, injection

    def mix(self, streams):
        if getattr(self, "use_tp2", False):
            norm0, norm1 = branch_norm_split(streams, self.norm)
            return self.mix_pre_normed(norm0, norm1)
        norm = branch_norm(streams, self.norm)
        low = project(norm, self.down)
        activation = low.new_empty((len(low), 256))
        injection = low.new_empty((len(low), 4)) if low.shape[1] == 260 else None
        _prepare_mix[(len(low),)](low, activation, injection, low.shape[1], enable_fp_fusion=False)
        gates = project(activation, self.up)
        mixed = streams.new_empty((len(streams), 2048))
        _mix_streams[(len(streams), 8)](gates, norm, mixed)
        return mixed, injection

    @staticmethod
    def combine(streams, output, injection):
        result = streams.new_empty((len(streams), 8192))
        _combine_streams[(len(streams) * 4, 4)](streams.contiguous(), output.contiguous(),
                                                injection.contiguous(), result, 512, enable_fp_fusion=False)
        return result


@triton.jit
def _ple_convolve(History, W, Value, Slots, Positions, Out, RING: tl.constexpr):
    row = tl.program_id(0)
    ch = tl.program_id(1) * 256 + tl.arange(0, 256)
    pos = tl.load(Positions + row)
    slot = tl.load(Slots + row).to(tl.int64)
    acc = tl.full((256,), 0., tl.float32)
    for i in tl.static_range(4):
        source = pos - (3 - i) * 3
        offset = (slot * RING + tl.maximum(0, source) % RING) * 8192 + ch
        x = tl.load(History + offset, source >= 0, other=0.).to(tl.float32)
        w = tl.load(W + ch * 4 + i).to(tl.float32)
        acc += x * w
    activated = (acc * tl.sigmoid(acc)).to(tl.bfloat16).to(tl.float32)
    value = tl.load(Value + row * 8192 + ch).to(tl.float32)
    tl.store(Out + row * 8192 + ch, value + activated)


def ple_convolution(values, norm, weight, history, batch):
    ring = history.shape[1]
    address = batch.token_slots.long() * ring + batch.positions % ring
    history.view(-1, 8192).index_copy_(0, address, norm)
    out = torch.empty_like(values)
    _ple_convolve[(len(values), 32)](history, weight, values, batch.token_slots, batch.positions, out, ring)
    return out


def index_rotate(x, weight, cos, sin):
    norm = F.rms_norm(x.float(), (128,), eps=1e-6)
    x = (norm * (1. + weight.float())).bfloat16()
    a, b = x[..., :32], x[..., 32:64]
    return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., 64:]), dim=-1)


def select_groups(query, keys, positions, count):
    """Score complete groups of four tokens and always include the causal unfinished tail."""
    scores = torch.matmul(query.float(), keys.float().T).relu_().sum(1)
    groups = torch.arange(len(keys), device=query.device)
    complete = (positions + 1) // 4
    valid = groups[None, :] < complete[:, None]
    scores.masked_fill_(~valid, -torch.inf)
    top = scores.topk(min(count, len(keys)), dim=-1, sorted=False).indices
    keep = top < complete[:, None]
    offsets = torch.arange(4, device=query.device)
    top_ids = (top[:, :, None] * 4 + offsets).flatten(1)
    top_valid = keep.repeat_interleave(4, dim=1)
    tail = complete[:, None] * 4 + offsets[:3]
    return torch.cat((top_ids, tail), 1), torch.cat((top_valid, tail <= positions[:, None]), 1)


@triton.jit
def _qsa_paged_attn_kernel(
    Q, K, V, Physical, Valid, Out,
    selected,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    h = tl.arange(0, 16)
    h_mask = h < GROUP
    d = tl.arange(0, 256)
    q_ptrs = Q + ((row * Q_HEADS + kv_head * GROUP + h[:, None]) * 256 + d[None, :])
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)

    m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, 256), dtype=tl.float32)

    s_off = tl.arange(0, BLOCK_S)
    for start in range(0, selected, BLOCK_S):
        s_idx = start + s_off
        in_range = s_idx < selected
        vld = tl.load(Valid + row * selected + s_idx, mask=in_range, other=False)
        addr = tl.load(Physical + row * selected + s_idx, mask=in_range, other=0).to(tl.int64)
        kv_base = (addr * KV_HEADS + kv_head) * 256
        k_tile = tl.load(K + kv_base[:, None] + d[None, :], mask=in_range[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k_tile), out_dtype=tl.float32) * 0.0625
        scores = tl.where(vld[None, :], scores, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        m_safe = tl.where(m_ij > -1e30, m_ij, 0.0)
        alpha = tl.exp(tl.where(m_i > -1e30, m_i - m_safe, -1e30))
        p = tl.where(vld[None, :], tl.exp(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v_tile = tl.load(V + kv_base[:, None] + d[None, :], mask=in_range[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v_tile, acc=acc, out_dtype=tl.float32)
        m_i = m_ij

    out_tile = (acc / tl.maximum(l_i[:, None], 1e-30)).to(tl.bfloat16)
    out_ptrs = Out + ((row * Q_HEADS + kv_head * GROUP + h[:, None]) * 256 + d[None, :])
    tl.store(out_ptrs, out_tile, mask=h_mask[:, None])


@triton.jit
def _qsa_paged_attn_split_kernel(
    Q, K, V, Physical, Valid, PartO, PartLSE,
    selected, chunk_s,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    sp = tl.program_id(2)
    s_begin = sp * chunk_s
    s_end = tl.minimum(s_begin + chunk_s, selected)
    h = tl.arange(0, 16)
    h_mask = h < GROUP
    d = tl.arange(0, 256)
    lse_base = ((row * KV_HEADS + kv_head) * SPLITS + sp) * GROUP
    o_base = lse_base * 256
    if s_begin >= selected:
        tl.store(PartLSE + lse_base + h, tl.full((16,), -float("inf"), dtype=tl.float32), mask=h_mask)
        return

    q_ptrs = Q + ((row * Q_HEADS + kv_head * GROUP + h[:, None]) * 256 + d[None, :])
    q = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)
    m_i = tl.full((16,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc = tl.zeros((16, 256), dtype=tl.float32)

    s_off = tl.arange(0, BLOCK_S)
    for start in range(s_begin, s_end, BLOCK_S):
        s_idx = start + s_off
        in_range = s_idx < s_end
        vld = tl.load(Valid + row * selected + s_idx, mask=in_range, other=False)
        addr = tl.load(Physical + row * selected + s_idx, mask=in_range, other=0).to(tl.int64)
        kv_base = (addr * KV_HEADS + kv_head) * 256
        k_tile = tl.load(K + kv_base[:, None] + d[None, :], mask=in_range[:, None], other=0.0)
        scores = tl.dot(q, tl.trans(k_tile), out_dtype=tl.float32) * 0.0625
        scores = tl.where(vld[None, :], scores, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        m_safe = tl.where(m_ij > -1e30, m_ij, 0.0)
        alpha = tl.exp(tl.where(m_i > -1e30, m_i - m_safe, -1e30))
        p = tl.where(vld[None, :], tl.exp(scores - m_safe[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v_tile = tl.load(V + kv_base[:, None] + d[None, :], mask=in_range[:, None], other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v_tile, acc=acc, out_dtype=tl.float32)
        m_i = m_ij

    inv_l = 1.0 / tl.maximum(l_i, 1e-30)
    tl.store(PartO + o_base + h[:, None] * 256 + d[None, :], acc * inv_l[:, None], mask=h_mask[:, None])
    lse = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf"))
    tl.store(PartLSE + lse_base + h, lse, mask=h_mask)


@triton.jit
def _qsa_merge_splits_kernel(
    PartO, PartLSE, Out,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // GROUP
    g = head % GROUP
    sp = tl.arange(0, SPLITS)
    d = tl.arange(0, 256)
    lse_ptrs = PartLSE + ((row * KV_HEADS + kv_head) * SPLITS + sp) * GROUP + g
    lse = tl.load(lse_ptrs)
    m = tl.max(lse, axis=0)
    m_safe = tl.where(m > -1e30, m, 0.0)
    w = tl.where(lse > -1e30, tl.exp(lse - m_safe), 0.0)
    w = w / tl.maximum(tl.sum(w, axis=0), 1e-30)
    o_ptrs = PartO + (((row * KV_HEADS + kv_head) * SPLITS + sp[:, None]) * GROUP + g) * 256 + d[None, :]
    vals = tl.load(o_ptrs, mask=(lse > -1e30)[:, None], other=0.0)
    out = tl.sum(vals * w[:, None], axis=0).to(tl.bfloat16)
    tl.store(Out + (row * Q_HEADS + head) * 256 + d, out)


def _qsa_paged_attn(query, k, v, physical, valid):
    """Fused Triton paged sparse attention: zero DRAM staging, ~37x faster than _indexed_context."""
    rows, q_heads, _ = query.shape
    kv_heads = k.shape[2]
    group = q_heads // kv_heads
    selected = physical.shape[1]
    if group > 16 or selected < 16:
        return _indexed_context(query, k, v, physical, valid)
    out = torch.empty_like(query)
    if rows * kv_heads <= 16 and selected >= 256:
        splits = 8 if rows * kv_heads <= 8 else 4
        chunk_s = triton.cdiv(triton.cdiv(selected, splits), 32) * 32
        part_o = torch.empty((rows, kv_heads, splits, group, 256), device=query.device, dtype=torch.float32)
        part_lse = torch.empty((rows, kv_heads, splits, group), device=query.device, dtype=torch.float32)
        _qsa_paged_attn_split_kernel[(rows, kv_heads, splits)](
            query, k, v, physical, valid, part_o, part_lse,
            selected, chunk_s,
            Q_HEADS=q_heads, KV_HEADS=kv_heads, GROUP=group, SPLITS=splits, BLOCK_S=32,
            num_warps=4, num_stages=2,
        )
        _qsa_merge_splits_kernel[(rows, q_heads)](
            part_o, part_lse, out,
            Q_HEADS=q_heads, KV_HEADS=kv_heads, GROUP=group, SPLITS=splits,
            num_warps=4,
        )
        return out
    _qsa_paged_attn_kernel[(rows, kv_heads)](
        query, k, v, physical, valid, out,
        selected,
        Q_HEADS=q_heads, KV_HEADS=kv_heads, GROUP=group, BLOCK_S=32,
        num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _stage_indexed_kv(K, V, Physical, TransposedK, PackedV, selected, SINGLE: tl.constexpr,
                      KV_HEADS: tl.constexpr = 2):
    row, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    token = block * 16 + tl.arange(0, 16)
    col = tl.arange(0, 256)
    address = tl.load(Physical + row * selected + token, token < selected, other=0)
    src = ((address * KV_HEADS + head) * 256)[:, None] + col[None, :]
    key = tl.load(K + src, token[:, None] < selected, other=0.).to(tl.float32)
    value = tl.load(V + src, token[:, None] < selected, other=0.).to(tl.float32)
    if SINGLE:
        dest = ((token * KV_HEADS + head) * 256)[:, None] + col[None, :]
        tl.store(TransposedK + dest, key, token[:, None] < selected)
        tl.store(PackedV + dest, value, token[:, None] < selected)
    else:
        base = (row * KV_HEADS + head) * selected * 256
        dest_k = base + col[:, None] * selected + token[None, :]
        tl.store(TransposedK + dest_k, tl.trans(key), token[None, :] < selected)
        tl.store(PackedV + base + token[:, None] * 256 + col[None, :], value, token[:, None] < selected)


def _indexed_context(query, k, v, physical, valid):
    # Write the two FP32 bmm operands directly from paged KV. Keep the selected
    # token order, the full softmax and the original BF16 output boundary.
    rows, selected = physical.shape
    q_heads = query.shape[1]
    kv_heads = k.shape[2]
    group = q_heads // kv_heads
    if rows == 1:
        # einsum can view a single query's interleaved heads without copying.
        # cuBLAS uses a different reduction for contiguous operands at this size.
        keys = query.new_empty((selected, kv_heads, 256), dtype=torch.float32).permute(1, 2, 0)
        values = query.new_empty((selected, kv_heads, 256), dtype=torch.float32).transpose(0, 1)
    else:
        keys = query.new_empty((rows * kv_heads, 256, selected), dtype=torch.float32)
        values = query.new_empty((rows * kv_heads, selected, 256), dtype=torch.float32)
    _stage_indexed_kv[(rows, kv_heads, triton.cdiv(selected, 16))](k, v, physical, keys, values, selected,
                                                                   rows == 1, kv_heads)
    scores = torch.bmm(query.float().reshape(rows * kv_heads, group, 256), keys).view(rows, kv_heads, group, selected) / 16
    prob = scores.masked_fill_(~valid[:, None, None, :], -torch.inf).softmax(-1)
    return torch.bmm(prob.view(rows * kv_heads, group, selected), values).view(rows, q_heads, 256).bfloat16()


class SparseAttention:
    def __init__(self, reader, prefix):
        self.qk = reader.get(prefix + "index_qk_proj.weight")
        self.wq = reader.get(prefix + "q_layernorm.weight")
        self.wk = reader.get(prefix + "k_layernorm.weight")

    def __call__(self, hidden, proj, layer, cos, sin, cache, batch):
        kv_layer = layer.index
        if not batch.qsa_history:
            return ops.attention(proj, layer.q_norm, layer.k_norm, cos, sin, cache, kv_layer, batch,
                                 skip_empty_splits=True)
        projected = project(hidden, self.qk)
        raw = cache.index_keys[kv_layer].view(-1, 128)
        raw.index_copy_(0, batch.addresses.long(), projected[:, -128:])
        if all(pos + length <= 2048 for _, pos, length, _ in batch.rows):
            return ops.attention(proj, layer.q_norm, layer.k_norm, cos, sin, cache, kv_layer, batch,
                                 skip_empty_splits=True)
        # Above the indexer's budget, filter individual query rows against causal group indices.
        n = len(proj)
        q_heads = cache.q_heads
        kv_heads = cache.kv_heads
        query = proj.new_empty((n, q_heads, 256))
        k, v = cache.k[kv_layer], cache.v[kv_layer]
        ops._qkv_rope[(n, q_heads + kv_heads)](proj, layer.q_norm, layer.k_norm, cos, sin, batch.positions,
                                               batch.addresses, query, k, v, kv_heads, q_heads)
        out = torch.empty_like(query)
        iq = index_rotate(projected[:, :512].reshape(n, 4, 128), self.wq,
                          cos[batch.positions.long(), None, :], sin[batch.positions.long(), None, :])
        offset = 0
        has_gcache = hasattr(cache, "index_group_keys")
        for slot, pos, length, _ in batch.rows:
            end = pos + length
            index = torch.arange(end, device=query.device)
            addresses = cache.table[slot, index // PAGE].long() * PAGE + index % PAGE
            complete = end // 4
            if has_gcache:
                done = cache.index_group_done[kv_layer][slot]
                if done > complete:
                    done = 0
                if done < complete:
                    g_pos = index[done * 4:complete * 4:4]
                    new_pooled = raw[addresses[done * 4:complete * 4]].view(complete - done, 4, 128).float().mean(1).bfloat16()
                    cache.index_group_keys[kv_layer, slot, done:complete] = index_rotate(new_pooled, self.wk, cos[g_pos], sin[g_pos])
                    cache.index_group_done[kv_layer][slot] = complete
                keys = cache.index_group_keys[kv_layer, slot, :complete]
            else:
                group_pos = index[:complete * 4:4]
                pooled = raw[addresses[:complete * 4]].view(complete, 4, 128).float().mean(1).bfloat16()
                keys = index_rotate(pooled, self.wk, cos[group_pos], sin[group_pos])
            for i in range(0, length, 128):
                j = min(i + 128, length)
                rows = slice(offset + i, offset + j)
                ids, valid = select_groups(iq[rows], keys, index[pos+i:pos+j], 512)
                physical = addresses[ids.clamp_max(end - 1)]
                out[rows] = _qsa_paged_attn(query[rows], k, v, physical, valid)
            offset += length
        gate = proj[:, :q_heads * 512].reshape(n, q_heads, 512)[:, :, 256:]
        return (out * gate.sigmoid()).flatten(1)
