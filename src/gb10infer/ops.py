"""Qwen3.5 BF16 kernels. A packed batch contains no inter-request padding."""

import math
import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from vllm.model_executor.layers.fla.ops import chunk_gated_delta_rule as _fla_chunk_gdn
except Exception:
    _fla_chunk_gdn = None


@triton.jit
def _residual_norm_2048(X, R, W, Y, Next, XS: tl.constexpr, RS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    s = tl.load(X + row * XS + col).to(tl.float32) + tl.load(R + row * RS + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(s * s, axis=0) / 2048. + 1.e-6)
    weight = tl.load(W + col).to(tl.float32)
    tl.store(Y + row * 2048 + col, (s * inv) * (1. + weight))
    tl.store(Next + row * 2048 + col, s)


def residual_norm_2048(x, residual, weight):
    y = x.new_empty(x.shape)
    next_residual = torch.empty_like(y)
    _residual_norm_2048[(len(x),)](x, residual, weight, y, next_residual, x.stride(0), residual.stride(0))
    return y, next_residual


@triton.jit
def _row_fp8(X, Q, Scale, WIDTH: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * STRIDE + col, col < WIDTH, other=0.).to(tl.float32)
    scale = tl.max(tl.abs(x), 0) / 448.
    scale = tl.where(scale > 0., scale, 1.)
    tl.store(Scale + row, scale)
    tl.store(Q + row.to(tl.int64) * WIDTH + col, tl.clamp(x / scale, -448., 448.), col < WIDTH)


def row_fp8(x):
    if x.stride(1) != 1:
        x = x.contiguous()
    rows, width = x.shape
    q = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    _row_fp8[(rows,)](x, q, scale, width, x.stride(0), triton.next_power_of_2(width), num_warps=8)
    return q, scale


@triton.jit
def _conv(X, W, Hist, Out, Trace, Off, Slots, Trials, STRIDE: tl.constexpr,
          DEPTH: tl.constexpr, ONE: tl.constexpr, TILE: tl.constexpr, DEFER: tl.constexpr = False,
          CONV_W: tl.constexpr = 8192):
    seq, block = tl.program_id(0), tl.program_id(1)
    col = block * TILE + tl.arange(0, TILE)
    slot = tl.load(Slots + seq)
    begin = tl.load(Off + seq)
    length = 1 if ONE else tl.load(Off + seq + 1) - begin
    state = Hist + slot * 3 * CONV_W + col
    p0 = tl.load(state).to(tl.float32)
    p1 = tl.load(state + CONV_W).to(tl.float32)
    p2 = tl.load(state + 2 * CONV_W).to(tl.float32)
    w0 = tl.load(W + col * 4).to(tl.float32)
    w1 = tl.load(W + col * 4 + 1).to(tl.float32)
    w2 = tl.load(W + col * 4 + 2).to(tl.float32)
    w3 = tl.load(W + col * 4 + 3).to(tl.float32)
    flags = tl.load(Trials + seq) if DEPTH else 0
    trial = flags & 1
    write = slot * DEPTH
    if DEFER:
        bank = (flags >> 1) & 1
        read = (2 * slot + bank) * DEPTH
        write = (2 * slot + 1 - bank) * DEPTH
        for j in range(flags >> 2):
            x = tl.load(Trace + (read + j) * CONV_W + col).to(tl.float32)
            p0, p1, p2 = p1, p2, x
        if (trial != 0) & (flags >= 4):
            tl.store(state, p0)
            tl.store(state + CONV_W, p1)
            tl.store(state + 2 * CONV_W, p2)
    for i in range(length):
        x = tl.load(X + (begin + i) * STRIDE + col).to(tl.float32)
        z = p0 * w0 + p1 * w1 + p2 * w2 + x * w3
        tl.store(Out + (begin + i) * CONV_W + col, z * tl.sigmoid(z))
        if DEPTH:
            if trial != 0:
                tl.store(Trace + (write + i) * CONV_W + col, x)
        p0, p1, p2 = p1, p2, x
    if trial == 0:
        tl.store(state, p0)
        tl.store(state + CONV_W, p1)
        tl.store(state + 2 * CONV_W, p2)


@triton.jit
def _delta(QKV, Proj, A, Dt, S, Out, Trace, Off, Slots, Trials,
           STRIDE: tl.constexpr, DEPTH: tl.constexpr, ONE: tl.constexpr, BV: tl.constexpr,
           DEFER: tl.constexpr = False, V_HEADS: tl.constexpr = 32):
    Q_WIDTH: tl.constexpr = (V_HEADS // 2) * 128
    CONV_W: tl.constexpr = V_HEADS * 256
    B_OFF: tl.constexpr = CONV_W + V_HEADS * 128
    A_OFF: tl.constexpr = B_OFF + V_HEADS
    seq, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(Slots + seq)
    start = tl.load(Off + seq)
    length = 1 if ONE else tl.load(Off + seq + 1) - start
    kcol = tl.arange(0, 128)
    vcol = tile * BV + tl.arange(0, BV)
    addr = S + ((slot * V_HEADS + head) * 128 + vcol[:, None]) * 128 + kcol[None, :]
    s = tl.load(addr)
    decay_weight = tl.load(A + head)
    dt = tl.load(Dt + head).to(tl.float32)
    flags = tl.load(Trials + seq) if DEPTH else 0
    trial = flags & 1
    write = slot * DEPTH
    if DEFER:
        bank = (flags >> 1) & 1
        read = (2 * slot + bank) * DEPTH
        write = (2 * slot + 1 - bank) * DEPTH
        # Replay the accepted prefix in the same tile that consumes the state.
        # The alternate trace bank is safe to overwrite even across independent CTAs.
        for j in range(flags >> 2):
            record = Trace + ((read + j) * V_HEADS + head) * 257
            k = tl.load(record + kcol)
            d = tl.load(record + 128 + vcol)
            decay = tl.load(record + 256)
            s = tl.fma(d[:, None], k[None, :], s * decay)
        if (trial != 0) & (flags >= 4):
            tl.store(addr, s)
    for step in range(length):
        row = start + step
        q = tl.load(QKV + row * CONV_W + (head // 2) * 128 + kcol).to(tl.float32)
        k = tl.load(QKV + row * CONV_W + Q_WIDTH + (head // 2) * 128 + kcol).to(tl.float32)
        v = tl.load(QKV + row * CONV_W + 2 * Q_WIDTH + head * 128 + vcol).to(tl.float32)
        q *= tl.rsqrt(tl.sum(q * q, 0) + 1e-6) * 0.08838834764831845
        k *= tl.rsqrt(tl.sum(k * k, 0) + 1e-6)
        b = tl.load(Proj + row * STRIDE + B_OFF + head).to(tl.float32)
        a = tl.load(Proj + row * STRIDE + A_OFF + head).to(tl.float32) + dt
        softplus = tl.maximum(a, 0.) + tl.log(1. + tl.exp(-tl.abs(a)))
        decay = tl.exp(decay_weight * softplus)
        s = s * decay
        delta = (v - tl.sum(s * k[None, :], 1)) * tl.sigmoid(b)
        s = tl.fma(delta[:, None], k[None, :], s)
        tl.store(Out + (row * V_HEADS + head) * 128 + vcol, tl.sum(s * q[None, :], 1))
        if DEPTH:
            if trial != 0:
                record = Trace + ((write + step) * V_HEADS + head) * 257
                if tile == 0:
                    tl.store(record + kcol, k)
                    tl.store(record + 256, decay)
                tl.store(record + 128 + vcol, delta)
    if trial == 0:
        tl.store(addr, s)


@triton.jit
def _commit_delta(State, Trace, Slots, Lengths, SLOTS: tl.constexpr, DEPTH: tl.constexpr,
                  V_HEADS: tl.constexpr = 32):
    i, layer_head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot, length = tl.load(Slots + i), tl.load(Lengths + i)
    layer, head = layer_head // V_HEADS, layer_head % V_HEADS
    kcol, vcol = tl.arange(0, 128), tile * 16 + tl.arange(0, 16)
    slot_key = (layer * SLOTS + slot).to(tl.int64)
    addr = State + ((slot_key * V_HEADS + head) * 128 + vcol[:, None]) * 128 + kcol[None, :]
    s = tl.load(addr)
    for j in range(length):
        record = Trace + ((slot_key * DEPTH + j) * V_HEADS + head) * 257
        k = tl.load(record + kcol)
        d = tl.load(record + 128 + vcol)
        decay = tl.load(record + 256)
        s = tl.fma(d[:, None], k[None, :], s * decay)
    tl.store(addr, s)


@triton.jit
def _commit_conv(State, Trace, Slots, Lengths, SLOTS: tl.constexpr, DEPTH: tl.constexpr,
                 CONV_W: tl.constexpr = 8192):
    i, layer, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot, length = tl.load(Slots + i), tl.load(Lengths + i)
    col = block * 256 + tl.arange(0, 256)
    state = State + (layer * SLOTS + slot) * 3 * CONV_W + col
    # Read all three values before overwriting the persistent window.
    p0, p1, p2 = tl.load(state), tl.load(state + CONV_W), tl.load(state + 2 * CONV_W)
    for j in range(length):
        x = tl.load(Trace + ((layer * SLOTS + slot) * DEPTH + j) * CONV_W + col)
        p0, p1, p2 = p1, p2, x
    tl.store(state, p0)
    tl.store(state + CONV_W, p1)
    tl.store(state + 2 * CONV_W, p2)


@triton.jit
def _gated_norm(Core, Proj, Weight, Out, STRIDE: tl.constexpr, SIGMOID_GATE: tl.constexpr,
                V_HEADS: tl.constexpr = 32):
    CONV_W: tl.constexpr = V_HEADS * 256
    row, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 128)
    idx = (row * V_HEADS + head) * 128 + col
    x = tl.load(Core + idx).to(tl.float32)
    z = tl.load(Proj + row * STRIDE + CONV_W + head * 128 + col).to(tl.float32)
    w = tl.load(Weight + col).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / 128. + 1e-6)
    if SIGMOID_GATE:
        tl.store(Out + idx, (y * w) * tl.sigmoid(z))
    else:
        tl.store(Out + idx, (y * w) * (z * tl.sigmoid(z)))


def gdn(proj, conv_weight, a_log_neg_exp, dt_bias, weight, cache, layer, batch, *, sigmoid_gate=False):
    n, stride = proj.shape
    v_heads = cache.gdn_v_heads
    conv_w = cache.gdn_conv_width
    conv = proj.new_empty((n, conv_w))
    core = proj.new_empty((n, v_heads * 128))
    out = torch.empty_like(core)
    depth = cache.trace_depth if cache.defer_gdn or batch.has_trials else 0
    _conv[(batch.size, conv_w // 256)](proj, conv_weight, cache.conv[layer], conv, cache.conv_trace[layer],
                                       batch.offsets, batch.slots, batch.trials, stride, depth, batch.one, 256,
                                       cache.defer_gdn, conv_w)
    if (_fla_chunk_gdn is not None and not batch.has_trials and n >= 64
            and os.environ.get("GB10_FLA_GDN", "1") == "1"
            and (not cache.defer_gdn or all(cache.pending[slot] == 0 for slot, _, _, _ in batch.rows))):
        k_heads = v_heads // 2
        q_w = k_heads * 128
        q_t = conv[:, :q_w].view(1, n, k_heads, 128).repeat_interleave(2, dim=2)
        k_t = conv[:, q_w:2 * q_w].view(1, n, k_heads, 128).repeat_interleave(2, dim=2)
        v_t = conv[:, 2 * q_w:].view(1, n, v_heads, 128)
        b_off = conv_w + v_heads * 128
        beta = torch.sigmoid(proj[:, b_off:b_off + v_heads].float()).unsqueeze(0)
        a = proj[:, b_off + v_heads:b_off + 2 * v_heads].float() + dt_bias.float()
        g = (a_log_neg_exp * F.softplus(a)).unsqueeze(0)
        if batch.size == 1:
            slot = batch.rows[0][0]
            s_in = cache.state[layer, slot:slot + 1]
            core_fla, s_out = _fla_chunk_gdn(
                q_t, k_t, v_t, g=g, beta=beta, scale=1.0 / math.sqrt(128),
                initial_state=s_in, output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            cache.state[layer, slot:slot + 1].copy_(s_out)
        else:
            slots_l = batch.slots.long()
            s_in = cache.state[layer].index_select(0, slots_l)
            cu_seqlens = batch.offsets.to(torch.int32)
            core_fla, s_out = _fla_chunk_gdn(
                q_t, k_t, v_t, g=g, beta=beta, scale=1.0 / math.sqrt(128),
                initial_state=s_in, output_final_state=True, cu_seqlens=cu_seqlens,
                use_qk_l2norm_in_kernel=True,
            )
            cache.state[layer].index_copy_(0, slots_l, s_out.to(cache.state.dtype))
        _gated_norm[(n, v_heads)](core_fla.reshape(n, v_heads * 128), proj, weight, out, stride,
                                  sigmoid_gate, v_heads, num_warps=4)
        return out
    # Use optimal value_tile and warp count per GPU head layout (TP=2 v_heads=16 vs single-GPU v_heads=32).
    if v_heads <= 16:
        if batch.size >= 4 and batch.uniform == 5:
            value_tile, delta_warps = 32, 8
        else:
            value_tile, delta_warps = 16, 4
    else:
        value_tile = 32 if sigmoid_gate and batch.has_trials and batch.uniform == 5 and batch.size == 1 else 16
        delta_warps = 4
    _delta[(batch.size, v_heads, 128 // value_tile)](conv, proj, a_log_neg_exp, dt_bias, cache.state[layer], core,
                                                     cache.delta_trace[layer], batch.offsets, batch.slots, batch.trials,
                                                     stride, depth, batch.one, value_tile, cache.defer_gdn, v_heads,
                                                     num_warps=delta_warps)
    _gated_norm[(n, v_heads)](core, proj, weight, out, stride, sigmoid_gate, v_heads, num_warps=4)
    return out


def commit_gdn(cache, slots, lengths):
    layers = cache.state.shape[0]
    v_heads = cache.gdn_v_heads
    conv_w = cache.gdn_conv_width
    _commit_delta[(len(slots), layers * v_heads, 8)](cache.state, cache.delta_trace, slots, lengths,
                                                     cache.max_seqs, cache.trace_depth, v_heads)
    _commit_conv[(len(slots), layers, conv_w // 256)](cache.conv, cache.conv_trace, slots, lengths,
                                                      cache.max_seqs, cache.trace_depth, conv_w)


@triton.jit
def _qkv_rope(Proj, Wq, Wk, Cos, Sin, Pos, Addresses, Q, Keys, Values,
              KV_HEADS: tl.constexpr = 4, Q_HEADS: tl.constexpr = 16):
    Q_PROJ_W: tl.constexpr = Q_HEADS * 512
    row, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 256)
    is_q = head < Q_HEADS
    kv_head = head - Q_HEADS
    packed = Proj + row * (Q_PROJ_W + 512 * KV_HEADS)
    base = packed + tl.where(is_q, head * 512, Q_PROJ_W + kv_head * 256)
    w = tl.load(tl.where(is_q, Wq + col, Wk + col)).to(tl.float32)
    x = tl.load(base + col).to(tl.float32)
    x = ((x * tl.rsqrt(tl.sum(x * x, 0) / 256. + 1e-6)) * (1. + w)).to(tl.bfloat16).to(tl.float32)
    other = tl.gather(x, col ^ 32, 0)
    pos = tl.load(Pos + row)
    c = tl.load(Cos + pos * 32 + col % 32).to(tl.float32)
    s = tl.load(Sin + pos * 32 + col % 32).to(tl.float32)
    rotary = x * c + tl.where(col < 32, -other, other) * s
    result = tl.where(col < 64, rotary, x)
    if is_q:
        tl.store(Q + (row * Q_HEADS + head) * 256 + col, result)
    else:
        dest = (tl.load(Addresses + row).to(tl.int64) * KV_HEADS + kv_head) * 256 + col
        tl.store(Keys + dest, result)
        tl.store(Values + dest, tl.load(packed + Q_PROJ_W + (KV_HEADS + kv_head) * 256 + col))


@triton.jit
def _attn_gate(A, Proj, Out, STRIDE: tl.constexpr, Q_HEADS: tl.constexpr = 16):
    row, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 256)
    i = (row * Q_HEADS + head) * 256 + col
    g = tl.load(Proj + row * STRIDE + head * 512 + 256 + col).to(tl.float32)
    tl.store(Out + i, tl.load(A + i).to(tl.float32) * tl.sigmoid(g))


@triton.jit
def _paged_short(Q, K, V, Proj, Table, Pos, Slots, Part, Out, PAGES: tl.constexpr, SPLITS: tl.constexpr,
                 KV_HEADS: tl.constexpr, SKIP_EMPTY: tl.constexpr, Q_HEADS: tl.constexpr = 16):
    Q_PROJ_W: tl.constexpr = Q_HEADS * 512
    row, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    pos, slot = tl.load(Pos + row), tl.load(Slots + row)
    if SKIP_EMPTY and SPLITS > 1:
        if split * 64 > pos:
            return
    t = split * 64 + tl.arange(0, 64)
    d = tl.arange(0, 256)
    valid = t <= pos
    page = tl.load(Table + slot * PAGES + t // 16, mask=valid, other=0)
    base = ((page.to(tl.int64) * 16 + t % 16) * KV_HEADS + head // (Q_HEADS // KV_HEADS)) * 256
    q = tl.load(Q + (row * Q_HEADS + head) * 256 + d).to(tl.float32)
    k = tl.load(K + base[:, None] + d[None, :], mask=valid[:, None], other=0.).to(tl.float32)
    v = tl.load(V + base[:, None] + d[None, :], mask=valid[:, None], other=0.).to(tl.float32)
    scores = tl.where(valid, tl.sum(k * q[None, :], 1) * 0.0625, -float("inf"))
    m = tl.maximum(tl.max(scores, 0), -1.e30)
    p = tl.exp(scores - m)
    denom = tl.sum(p, 0)
    y = tl.sum(p[:, None] * v, 0) / tl.maximum(denom, 1.e-30)
    if SPLITS == 1:
        gate = tl.load(Proj + row * (Q_PROJ_W + 512 * KV_HEADS) + head * 512 + 256 + d).to(tl.float32)
        tl.store(Out + (row * Q_HEADS + head) * 256 + d, y.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(gate))
    else:
        o = Part + ((row * Q_HEADS + head) * SPLITS + split) * 257
        tl.store(o + d, y)
        tl.store(o + 256, tl.where(denom > 0, m + tl.log(denom), -float("inf")))


@triton.jit
def _merge_short(Part, Proj, Out, Pos, SPLITS: tl.constexpr, STRIDE: tl.constexpr, SKIP_EMPTY: tl.constexpr,
                 Q_HEADS: tl.constexpr = 16):
    row, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    d = tile * 32 + tl.arange(0, 32)
    s = tl.arange(0, SPLITS)
    part = Part + ((row * Q_HEADS + head) * SPLITS + s) * 257
    # A shorter request can leave entire partitions unwritten in the shared batch layout.
    active = s * 64 <= tl.load(Pos + row) if SKIP_EMPTY else tl.full((SPLITS,), True, tl.int1)
    lse = tl.load(part + 256, mask=active, other=-float("inf"))
    p = tl.exp(lse - tl.max(lse, 0))
    values = tl.load(part[:, None] + d[None, :], mask=active[:, None], other=0.)
    y = tl.sum(values * p[:, None], 0) / tl.sum(p, 0)
    g = tl.load(Proj + row * STRIDE + head * 512 + 256 + d).to(tl.float32)
    tl.store(Out + (row * Q_HEADS + head) * 256 + d, y.to(tl.bfloat16).to(tl.float32) * tl.sigmoid(g))


def attention(proj, wq, wk, cos, sin, cache, layer, batch, *, skip_empty_splits=False):
    q_heads = cache.q_heads
    q = proj.new_empty((len(proj), q_heads, 256))
    k, v = cache.k[layer], cache.v[layer]
    _qkv_rope[(len(q), q_heads + cache.kv_heads)](proj, wq, wk, cos, sin, batch.positions, batch.addresses,
                                                  q, k, v, cache.kv_heads, q_heads)
    out = proj.new_empty((len(q), q_heads * 256))
    if batch.splits:
        splits = batch.splits
        part = torch.empty((len(q), q_heads, splits, 257), device=q.device, dtype=torch.float32) if splits > 1 else out
        _paged_short[(len(q), q_heads, splits)](q, k, v, proj, cache.table, batch.positions, batch.token_slots,
                                                part, out, cache.table.shape[1], splits, cache.kv_heads,
                                                skip_empty_splits, q_heads, num_warps=8)
        if splits > 1:
            _merge_short[(len(q), q_heads, 8)](part, proj, out, batch.positions, splits, proj.shape[1],
                                               skip_empty_splits, q_heads)
    else:
        context = cache.attention.run(q, (k, v))
        _attn_gate[(len(q), q_heads)](context, proj, out, proj.shape[1], q_heads)
    return out


@triton.jit
def _swiglu(GateUp, Out, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    col = block * TILE + tl.arange(0, TILE)
    gate = tl.load(GateUp + row * (2 * WIDTH) + col).to(tl.float32)
    up = tl.load(GateUp + row * (2 * WIDTH) + WIDTH + col).to(tl.float32)
    tl.store(Out + row * WIDTH + col, (gate * tl.sigmoid(gate)) * up)


def swiglu(x):
    width = x.shape[1] // 2
    out = x.new_empty((len(x), width))
    _swiglu[(len(x), width // 256)](x, out, width, 256)
    return out


@triton.jit
def _swiglu_fp8(GateUp, Q, Scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    src = GateUp + row.to(tl.int64) * (2 * WIDTH) + col
    gate = tl.load(src, col < WIDTH, other=0.).to(tl.float32)
    up = tl.load(src + WIDTH, col < WIDTH, other=0.).to(tl.float32)
    # Match the BF16 boundary consumed by the separate activation quantizer.
    x = ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16).to(tl.float32)
    scale = tl.max(tl.abs(x), 0) / 448.
    scale = tl.where(scale > 0., scale, 1.)
    tl.store(Scale + row, scale)
    tl.store(Q + row.to(tl.int64) * WIDTH + col, tl.clamp(x / scale, -448., 448.), col < WIDTH)


def swiglu_fp8(x):
    rows, double_width = x.shape
    width = double_width // 2
    q = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    _swiglu_fp8[(rows,)](x, q, scale, width, triton.next_power_of_2(width), num_warps=8)
    return q, scale


@triton.jit
def _draft_candidates(Logits, Rows, Ids, VOCAB: tl.constexpr, PREFIX: tl.constexpr, GROUP: tl.constexpr):
    seq, group = tl.program_id(0), tl.program_id(1)
    col = PREFIX + group * GROUP + tl.arange(0, GROUP)
    row = tl.load(Rows + seq).to(tl.int64)
    score = tl.load(Logits + row * VOCAB + col, col < VOCAB, other=-float("inf")).to(tl.float32)
    winner = PREFIX + group * GROUP + tl.argmax(score, 0)
    tl.store(Ids + seq * tl.num_programs(1) + group, winner)


def draft_candidates(logits, rows, prefix):
    # One representative per block of the remaining vocabulary, per live request.
    groups = triton.cdiv(logits.shape[1] - prefix, 256)
    out = torch.empty((len(rows), groups), dtype=torch.int32, device=logits.device)
    _draft_candidates[(len(rows), groups)](logits, rows, out, logits.shape[1], prefix, 256)
    return out


@triton.jit
def _score_draft_rows(Hidden, W, Ids, Scores, GROUPS: tl.constexpr, TILE: tl.constexpr, WIDTH: tl.constexpr):
    seq = tl.program_id(0)
    g = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, WIDTH)
    token = tl.load(Ids + seq * GROUPS + g, g < GROUPS, other=0).to(tl.int64)
    w = tl.load(W + token[:, None] * WIDTH + col[None, :], g[:, None] < GROUPS, other=0.)
    h = tl.load(Hidden + seq * WIDTH + col).to(tl.float32)
    score = tl.sum(w.to(tl.float32) * h[None, :], 1)
    tl.store(Scores + seq * GROUPS + g, score, g < GROUPS)


@triton.jit
def _choose_draft_token(Ids, Scores, BestScore, BestId, Out, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    seq = tl.program_id(0)
    g = tl.arange(0, BLOCK)
    scores = tl.load(Scores + seq * GROUPS + g, g < GROUPS, other=-float("inf")).to(tl.float32)
    which = tl.argmax(scores, 0)
    tail_id = tl.load(Ids + seq * GROUPS + which)
    # Prefix token IDs are smaller and win BF16 ties.
    keep = tl.load(BestScore + seq).to(tl.float32) >= tl.max(scores, 0)
    tl.store(Out + seq, tl.where(keep, tl.load(BestId + seq), tail_id))


def _draft_row_scores(hidden, weight, candidates):
    rows, groups = candidates.shape
    scores = hidden.new_empty((rows, groups))
    _score_draft_rows[(rows, triton.cdiv(groups, 4))](hidden, weight, candidates, scores, groups, 4,
                                                      hidden.shape[1])
    return scores


def rerank_draft_candidates(hidden, weight, tail_ids, prefix_estimates):
    # Prefix IDs precede the tail and each tail block supplies one ID in vocabulary order.
    # Sorting the small shortlist makes BF16 score ties choose the lowest token ID.
    count = min(16, prefix_estimates.shape[-1])
    prefix_ids = prefix_estimates.topk(count, dim=-1).indices.sort(dim=-1).values.int()
    candidates = torch.cat((prefix_ids, tail_ids), dim=-1)
    best = _draft_row_scores(hidden, weight, candidates).argmax(dim=-1, keepdim=True)
    return candidates.gather(1, best).flatten().long()


def rerank_draft_candidates_local(hidden, tail_weight, tail_ids, prefix_estimates, *,
                                  prefix_weight=None, prefix_offset=0, tail_offset=0):
    """Score local prefix shortlist and local tail candidates, returning (best_score_fp32, best_global_id_int32)."""
    count = min(16, prefix_estimates.shape[-1])
    prefix_ids = prefix_estimates.topk(count, dim=-1).indices.sort(dim=-1).values.int()
    if prefix_weight is None or prefix_weight is tail_weight:
        candidates = torch.cat((prefix_ids + prefix_offset, tail_ids), dim=-1)
        scores = _draft_row_scores(hidden, tail_weight, candidates)
        best_val, best_pos = scores.max(dim=-1)
        best_id = candidates.gather(1, best_pos[:, None]).flatten() + tail_offset
        return best_val.float(), best_id.int()
    p_scores = _draft_row_scores(hidden, prefix_weight, prefix_ids)
    t_scores = _draft_row_scores(hidden, tail_weight, tail_ids)
    p_val, p_pos = p_scores.max(dim=-1)
    t_val, t_pos = t_scores.max(dim=-1)
    p_id = prefix_ids.gather(1, p_pos[:, None]).flatten().int() + prefix_offset
    t_id = tail_ids.gather(1, t_pos[:, None]).flatten().int() + tail_offset
    p_f, t_f = p_val.float(), t_val.float()
    take_p = (p_f > t_f) | ((p_f == t_f) & (p_id < t_id))
    return torch.where(take_p, p_f, t_f), torch.where(take_p, p_id, t_id)


def score_draft_candidates(hidden, weight, candidates, prefix_logits):
    rows, groups = candidates.shape
    scores = _draft_row_scores(hidden, weight, candidates)
    best_score, best_id = prefix_logits.max(-1)
    out = torch.empty_like(best_id)
    _choose_draft_token[(rows,)](candidates, scores, best_score, best_id, out, groups,
                                 triton.next_power_of_2(groups))
    return out
