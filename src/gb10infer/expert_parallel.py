"""Two-GB10 Qwen4 distributed execution with zero-copy dual-rail RDMA and hybrid TP+EP."""

from contextlib import contextmanager
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import struct

import torch
import torch.distributed as dist

from . import ops
from .cache import Batch, HybridCache
from .moe import CompressedInt4Experts
from .qwen4_ops import HyperConnection


CMD_STOP = 0
CMD_TARGET = 1
CMD_DRAFT_INIT = 2
CMD_DRAFT_STEP = 3

EV_ACQUIRE = 1
EV_RELEASE = 2
EV_COMMIT = 3


def _pack_ints(buf, seq):
    buf.extend(struct.pack("<I", len(seq)))
    if seq:
        buf.extend(struct.pack(f"<{len(seq)}i", *seq))


def _unpack_ints(mv, off):
    (n,) = struct.unpack_from("<I", mv, off)
    off += 4
    if not n:
        return [], off
    vals = list(struct.unpack_from(f"<{n}i", mv, off))
    return vals, off + 4 * n


def _pack_rows(buf, rows):
    buf.extend(struct.pack("<I", len(rows)))
    for slot, base, length, trial in rows:
        buf.extend(struct.pack("<iiii", slot, base, length, int(trial)))


def _unpack_rows(mv, off):
    (n,) = struct.unpack_from("<I", mv, off)
    off += 4
    rows = []
    for _ in range(n):
        slot, base, length, trial = struct.unpack_from("<iiii", mv, off)
        off += 16
        rows.append((slot, base, length, bool(trial)))
    return rows, off


def _pack_events(buf, events):
    buf.extend(struct.pack("<I", len(events)))
    for op, *args in events:
        if op == "acquire":
            buf.extend(struct.pack("<Bii", EV_ACQUIRE, args[0], args[1]))
        elif op == "release":
            buf.extend(struct.pack("<Bi", EV_RELEASE, args[0]))
        elif op == "commit":
            buf.append(EV_COMMIT)
            _pack_ints(buf, args[0])
            _pack_ints(buf, args[1])
        else:
            raise ValueError(f"unknown cache event {op}")


def _unpack_events(mv, off):
    (n,) = struct.unpack_from("<I", mv, off)
    off += 4
    events = []
    for _ in range(n):
        code = mv[off]
        off += 1
        if code == EV_ACQUIRE:
            slot, limit = struct.unpack_from("<ii", mv, off)
            off += 8
            events.append(("acquire", slot, limit))
        elif code == EV_RELEASE:
            (slot,) = struct.unpack_from("<i", mv, off)
            off += 4
            events.append(("release", slot))
        elif code == EV_COMMIT:
            slots, off = _unpack_ints(mv, off)
            lengths, off = _unpack_ints(mv, off)
            events.append(("commit", slots, lengths))
        else:
            raise ValueError(f"unknown binary cache event {code}")
    return events, off


def _encode_target(events, rows, ids, selected, need_full_logits, allow_capture):
    buf = bytearray(struct.pack("<BBB", CMD_TARGET, int(need_full_logits), int(allow_capture)))
    _pack_events(buf, events)
    _pack_rows(buf, rows)
    _pack_ints(buf, ids)
    _pack_ints(buf, selected)
    return bytes(buf)


def _encode_draft_init(rows, shifted, cond_indices, ready_indices, score_rows, allow_capture, do_propose,
                       unroll_depth=0, ready_slots=(), ready_pos=()):
    buf = bytearray(struct.pack("<BBBB", CMD_DRAFT_INIT, int(allow_capture), int(do_propose), int(unroll_depth)))
    _pack_rows(buf, rows)
    _pack_ints(buf, shifted)
    _pack_ints(buf, cond_indices)
    _pack_ints(buf, ready_indices)
    _pack_ints(buf, score_rows)
    if unroll_depth > 0:
        _pack_ints(buf, ready_slots)
        _pack_ints(buf, ready_pos)
    return bytes(buf)


def _encode_draft_step(next_rows, next_ids, keep_indices, allow_capture):
    has_keep = keep_indices is not None
    buf = bytearray(struct.pack("<BBB", CMD_DRAFT_STEP, int(allow_capture), int(has_keep)))
    _pack_rows(buf, next_rows)
    _pack_ints(buf, next_ids)
    if has_keep:
        _pack_ints(buf, keep_indices)
    return bytes(buf)


def _decode_command(raw):
    mv = memoryview(raw)
    cmd = mv[0]
    if cmd == CMD_STOP:
        return (CMD_STOP,)
    if cmd == CMD_TARGET:
        need_full_logits = bool(mv[1])
        allow_capture = bool(mv[2])
        off = 3
        events, off = _unpack_events(mv, off)
        rows, off = _unpack_rows(mv, off)
        ids, off = _unpack_ints(mv, off)
        selected, off = _unpack_ints(mv, off)
        return (CMD_TARGET, events, rows, ids, selected, need_full_logits, allow_capture)
    if cmd == CMD_DRAFT_INIT:
        allow_capture = bool(mv[1])
        do_propose = bool(mv[2])
        unroll_depth = int(mv[3])
        off = 4
        rows, off = _unpack_rows(mv, off)
        shifted, off = _unpack_ints(mv, off)
        cond_indices, off = _unpack_ints(mv, off)
        ready_indices, off = _unpack_ints(mv, off)
        score_rows, off = _unpack_ints(mv, off)
        ready_slots, ready_pos = [], []
        if unroll_depth > 0:
            ready_slots, off = _unpack_ints(mv, off)
            ready_pos, off = _unpack_ints(mv, off)
        return (CMD_DRAFT_INIT, rows, shifted, cond_indices, ready_indices, score_rows, allow_capture, do_propose,
                unroll_depth, ready_slots, ready_pos)
    if cmd == CMD_DRAFT_STEP:
        allow_capture = bool(mv[1])
        has_keep = bool(mv[2])
        off = 3
        next_rows, off = _unpack_rows(mv, off)
        next_ids, off = _unpack_ints(mv, off)
        keep_indices = None
        if has_keep:
            keep_indices, off = _unpack_ints(mv, off)
        return (CMD_DRAFT_STEP, next_rows, next_ids, keep_indices, allow_capture)
    raise ValueError(f"unknown control command {cmd}")


class ParallelInt4Experts(CompressedInt4Experts):
    def __call__(self, x, probabilities, ids):
        partial = super().__call__(x, probabilities, ids)
        dist.all_reduce(partial)
        return partial.to(x.dtype)


class LeaderCache(HybridCache):
    """Batch slot lifetimes and accepted GDN lengths into the next target command."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events = []

    def acquire(self, limit):
        slot = super().acquire(limit)
        if slot is not None:
            self.events.append(("acquire", slot, limit))
        return slot

    def release(self, slot):
        super().release(slot)
        self.events.append(("release", slot))

    def commit(self, slots, lengths):
        super().commit(slots, lengths)
        if slots:
            self.events.append(("commit", slots, lengths))


def _load_rdma_module(path):
    spec = importlib.util.spec_from_file_location("gb10_rdma", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load RDMA extension from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _try_init_rdma(store, rank):
    if os.environ.get("GB10_RDMA_DISABLE", "0") == "1":
        return None
    so_env = os.environ.get("GB10_RDMA_SO")
    candidates = [Path(so_env)] if so_env else [
        Path("/rdma/gb10_rdma.so"),
        Path.home() / ".cache/gb10infer/rdma/gb10_rdma.so",
    ]
    so_path = next((p for p in candidates if p.is_file()), None)
    if so_path is None:
        return None
    hcas_env = os.environ.get("GB10_RDMA_HCAS") or os.environ.get("NCCL_IB_HCA", "")
    hcas = []
    for item in hcas_env.split(","):
        name = item.strip().lstrip("=").split(":")[0].strip()
        if name:
            hcas.append(name)
    if not hcas:
        return None
    gid_index = int(os.environ.get("GB10_RDMA_GID_INDEX", os.environ.get("NCCL_IB_GID_INDEX", "3")))
    qps_per_rail = int(os.environ.get("GB10_RDMA_QPS_PER_RAIL", "2"))
    dual_thresh = int(os.environ.get("GB10_RDMA_DUAL_THRESHOLD", "4096"))
    cpu_core = int(os.environ.get("GB10_RDMA_CPU_CORE", "19"))
    use_huge = os.environ.get("GB10_RDMA_HUGEPAGE", "1") == "1"
    mod = _load_rdma_module(so_path)
    comm = mod.RdmaComm(rank, hcas, gid_index, 4 * 1024 * 1024, dual_thresh, cpu_core, qps_per_rail, use_huge, True)
    store.set(f"rdma_handshake_{rank}", comm.local_handshake())
    peer_meta = store.get(f"rdma_handshake_{1 - rank}")
    comm.connect(peer_meta)
    return mod, comm


class ExpertParallel:
    def __init__(self, store, rank, device, *, rdma=None, rdma_mod=None, mode=None, moe_wire_bf16=True):
        self.store, self.rank, self.device = store, rank, device
        self.rdma = rdma
        self.rdma_mod = rdma_mod
        if mode is None:
            mode = os.environ.get("GB10_EP_MODE", "tp2" if rdma is not None else "legacy")
        self.mode = mode
        self.is_tp2 = mode in ("tp2", "tp2_ep")
        self.hc_tp2 = self.is_tp2 and rdma is not None and os.environ.get("GB10_HC_TP2", "1") == "1"
        self.ple_remote = self.is_tp2 and rdma is not None and os.environ.get("GB10_PLE_RANK1_ONLY", "1") == "1"
        self.ple_gather_u8 = getattr(rdma_mod, "ple_gather_u8", None) if rdma_mod is not None else None
        self.ple_touch_pages = getattr(rdma_mod, "ple_touch_pages", None) if rdma_mod is not None else None
        self.ple_dequant_fp8_bf16 = getattr(rdma_mod, "ple_dequant_fp8_bf16", None) if rdma_mod is not None else None
        self.fused_router = getattr(rdma_mod, "fused_router_topk8", None) if rdma_mod is not None else None
        self.fused_router_sgate = getattr(rdma_mod, "fused_router_topk8_sgate", None) if rdma_mod is not None else None
        self.fast_align_experts = getattr(rdma_mod, "fast_align_experts", None) if rdma_mod is not None else None
        self.moe_wire_bf16 = moe_wire_bf16
        self.cache_type = LeaderCache if rank == 0 else HybridCache

    def close(self):
        if self.rdma is not None:
            self.rdma.close()
            self.rdma = None

    # ---------- Collective helpers (CUDA Graph compatible) ----------

    def all_reduce_bf16(self, x):
        x = x.contiguous()
        if self.rdma is not None:
            out = torch.empty_like(x)
            self.rdma.all_reduce_bf16(x, out)
            return out
        tmp = x.clone()
        dist.all_reduce(tmp)
        return tmp

    def all_reduce_bf16_prepare_mix(self, low_partial, inject=True):
        low_partial = low_partial.contiguous()
        act = low_partial.new_empty((len(low_partial), 256))
        inj = low_partial.new_empty((len(low_partial), 4)) if inject else low_partial.new_empty((0,))
        self.rdma.all_reduce_bf16_prepare_mix(low_partial, act, inj)
        return act, (inj if inject else None)

    def send_to_peer(self, x):
        self.rdma.send_to_peer(x.contiguous())

    def recv_from_peer(self, dst):
        self.rdma.recv_from_peer(dst)

    def all_reduce_bf16_hc_combine(self, x, streams, injection):
        x = x.contiguous()
        streams = streams.contiguous()
        injection = injection.contiguous()
        if self.rdma is not None:
            out = torch.empty_like(streams)
            self.rdma.all_reduce_bf16_hc_combine(x, streams, injection, out)
            return out
        tmp = x.clone()
        dist.all_reduce(tmp)
        return HyperConnection.combine(streams, tmp, injection)

    def all_reduce_bf16_hc_combine_norm(self, x, streams, injection, norm_w):
        x = x.contiguous()
        streams = streams.contiguous()
        injection = injection.contiguous()
        out = torch.empty_like(streams)
        norm0 = streams.new_empty((len(streams), 4096))
        norm1 = streams.new_empty((len(streams), 4096))
        self.rdma.all_reduce_bf16_hc_combine_norm(x, streams, injection, norm_w, out, norm0, norm1)
        return out, norm0, norm1

    def all_reduce_moe_hc_combine(self, routed_fp32, shared_bf16, gate_bf16, streams, injection):
        routed_fp32 = routed_fp32.contiguous()
        shared_bf16 = shared_bf16.contiguous()
        gate_bf16 = gate_bf16.contiguous()
        streams = streams.contiguous()
        injection = injection.contiguous()
        if self.rdma is not None:
            out = torch.empty_like(streams)
            self.rdma.all_reduce_moe_hc_combine(
                routed_fp32, shared_bf16, gate_bf16, streams, injection, out, self.moe_wire_bf16)
            return out
        gain = torch.sigmoid(gate_bf16.float()).to(shared_bf16.dtype).float()
        local = routed_fp32 + shared_bf16.float() * gain
        dist.all_reduce(local)
        return HyperConnection.combine(streams, local.to(streams.dtype), injection)

    def all_reduce_moe_topk8_hc_combine(self, routed_topk_bf16, shared_bf16, gate_bf16, streams, injection):
        routed_topk_bf16 = routed_topk_bf16.contiguous()
        shared_bf16 = shared_bf16.contiguous()
        gate_bf16 = gate_bf16.contiguous()
        streams = streams.contiguous()
        injection = injection.contiguous()
        out = torch.empty_like(streams)
        self.rdma.all_reduce_moe_topk8_hc_combine(
            routed_topk_bf16, shared_bf16, gate_bf16, streams, injection, out, self.moe_wire_bf16)
        return out

    def all_reduce_moe_topk8_hc_combine_norm(self, routed_topk_bf16, shared_bf16, gate_bf16, streams, injection, norm_w):
        routed_topk_bf16 = routed_topk_bf16.contiguous()
        shared_bf16 = shared_bf16.contiguous()
        gate_bf16 = gate_bf16.contiguous()
        streams = streams.contiguous()
        injection = injection.contiguous()
        out = torch.empty_like(streams)
        norm0 = streams.new_empty((len(streams), 4096))
        norm1 = streams.new_empty((len(streams), 4096))
        self.rdma.all_reduce_moe_topk8_hc_combine_norm(
            routed_topk_bf16, shared_bf16, gate_bf16, streams, injection, norm_w, out, norm0, norm1)
        return out, norm0, norm1

    def exchange_peer(self, x):
        x = x.contiguous()
        peer = torch.empty_like(x)
        if self.rdma is not None:
            nbytes = x.numel() * x.element_size()
            if nbytes <= 4 * 1024 * 1024:
                self.rdma.exchange_peer(x, peer)
                return peer
            # Chunk large non-greedy full-vocab exchanges cleanly.
            flat_x = x.view(torch.uint8).reshape(-1)
            flat_p = peer.view(torch.uint8).reshape(-1)
            chunk = 3 * 1024 * 1024
            for start in range(0, nbytes, chunk):
                end = min(start + chunk, nbytes)
                self.rdma.exchange_peer(flat_x[start:end], flat_p[start:end])
            return peer
        gathered = [torch.empty_like(x), torch.empty_like(x)]
        dist.all_gather(gathered, x)
        return gathered[1 - self.rank]

    # ---------- Control plane ----------

    def _send_ctrl(self, raw):
        if self.rdma is not None:
            self.rdma.ctrl_send(raw)
        else:
            self.store.queue_push("target_bin", raw)

    def _recv_ctrl(self):
        if self.rdma is not None:
            return self.rdma.ctrl_recv()
        while True:
            try:
                return self.store.queue_pop("target_bin")
            except dist.DistStoreError as error:
                if "wait timeout" in str(error):
                    continue
                raise

    # Legacy API kept intact for unit tests and legacy mode.
    def submit(self, cache, rows, ids, allow_capture):
        self.store.queue_push("target", json.dumps([cache.events, rows, ids, allow_capture]))
        cache.events.clear()

    def submit_target(self, cache, rows, ids, selected, need_full_logits, allow_capture):
        raw = _encode_target(cache.events, rows, ids, selected, need_full_logits, allow_capture)
        cache.events.clear()
        self._send_ctrl(raw)

    def submit_draft_init(self, rows, shifted, cond_indices, ready_indices, score_rows, allow_capture, do_propose,
                          unroll_depth=0, ready_slots=(), ready_pos=()):
        raw = _encode_draft_init(rows, shifted, cond_indices, ready_indices, score_rows, allow_capture, do_propose,
                                 unroll_depth, ready_slots, ready_pos)
        self._send_ctrl(raw)

    def submit_draft_step(self, next_rows, next_ids, keep_indices, allow_capture):
        raw = _encode_draft_step(next_rows, next_ids, keep_indices, allow_capture)
        self._send_ctrl(raw)

    def send_stop(self):
        if self.is_tp2:
            self._send_ctrl(bytes([CMD_STOP]))
        else:
            self.store.queue_push("target", "null")

    @torch.inference_mode()
    def follow(self, engine):
        if not self.is_tp2:
            return self._follow_legacy(engine)
        cache = engine.cache
        runner = engine.runner
        last_target_hidden = None
        last_target_logits = None
        last_draft_hidden = None
        last_tail_ids = None
        while True:
            cmd = _decode_command(self._recv_ctrl())
            tag = cmd[0]
            if tag == CMD_STOP:
                return
            if tag == CMD_TARGET:
                _, events, rows, ids, selected, need_full_logits, allow_capture = cmd
                for op, *args in events:
                    if op == "acquire":
                        slot, limit = args
                        if cache.acquire(limit) != slot:
                            raise RuntimeError("expert ranks assigned different request slots")
                    elif op == "release":
                        cache.release(*args)
                    elif op == "commit":
                        cache.commit(*args)
                    else:
                        raise ValueError(f"unknown cache event {op}")
                batch = Batch(cache, rows)
                batch.host_ids, batch.allow_capture = ids, allow_capture
                last_target_hidden = runner.forward(engine._ids(ids), batch)
                last_target_logits = None
                if selected:
                    if len(selected) == len(last_target_hidden) and selected[0] == 0 and selected[-1] == len(last_target_hidden) - 1:
                        sel_hidden = last_target_hidden
                    elif len(selected) == 1:
                        sel_hidden = last_target_hidden[selected[0]:selected[0] + 1]
                    else:
                        sel_hidden = last_target_hidden.index_select(0, engine._ids(selected))
                    last_target_logits, _ = runner.greedy_and_logits(sel_hidden, need_full_logits,
                                                                     allow_capture=allow_capture)
            elif tag == CMD_DRAFT_INIT:
                (_, rows, shifted, cond_indices, ready_indices, score_rows, allow_capture, do_propose,
                 unroll_depth, ready_slots, ready_pos) = cmd
                if (len(cond_indices) == len(last_target_hidden) and cond_indices[0] == 0
                        and cond_indices[-1] == len(last_target_hidden) - 1):
                    cond = last_target_hidden
                elif cond_indices and cond_indices[-1] - cond_indices[0] + 1 == len(cond_indices):
                    cond = last_target_hidden[cond_indices[0]:cond_indices[-1] + 1]
                else:
                    cond = last_target_hidden.index_select(0, engine._ids(cond_indices))
                batch = Batch(cache, rows, draft=True)
                batch.allow_capture = allow_capture
                dh = runner.forward(engine._ids(shifted), batch, cond)
                last_tail_ids = None
                last_draft_hidden = None
                if ready_indices:
                    if engine.draft_vocab_prefix:
                        last_tail_ids = ops.draft_candidates(last_target_logits, engine._ids(score_rows), 0)
                    if len(ready_indices) == 1:
                        last_draft_hidden = dh[ready_indices[0]:ready_indices[0] + 1]
                    elif len(ready_indices) == len(dh) and ready_indices[0] == 0 and ready_indices[-1] == len(dh) - 1:
                        last_draft_hidden = dh
                    else:
                        last_draft_hidden = dh.index_select(0, engine._ids(ready_indices))
                    if unroll_depth > 0:
                        step_batches = Batch.make_draft_steps(cache, ready_slots, ready_pos, unroll_depth - 1)
                        runner.propose_unrolled_parallel(last_draft_hidden, last_tail_ids, engine.draft_vocab_prefix,
                                                         step_batches, unroll_depth, allow_capture=allow_capture)
                    elif do_propose:
                        runner.propose_parallel(last_draft_hidden, last_tail_ids, engine.draft_vocab_prefix)
            elif tag == CMD_DRAFT_STEP:
                _, next_rows, next_ids, keep_indices, allow_capture = cmd
                if keep_indices is not None:
                    keep = engine._ids(keep_indices)
                    if last_tail_ids is not None:
                        last_tail_ids = last_tail_ids.index_select(0, keep)
                    prev = last_draft_hidden.index_select(0, keep)
                else:
                    prev = last_draft_hidden
                batch = Batch(cache, next_rows, draft=True)
                batch.allow_capture = allow_capture
                last_draft_hidden = runner.forward(engine._ids(next_ids), batch, prev)
                runner.propose_parallel(last_draft_hidden, last_tail_ids, engine.draft_vocab_prefix)

    @torch.inference_mode()
    def _follow_legacy(self, engine):
        cache = engine.cache
        while True:
            try:
                payload = self.store.queue_pop("target")
            except dist.DistStoreError as error:
                if "wait timeout" in str(error):
                    continue
                raise
            command = json.loads(payload)
            if command is None:
                return
            events, rows, ids, allow_capture = command
            for op, *args in events:
                if op == "acquire":
                    slot, limit = args
                    if cache.acquire(limit) != slot:
                        raise RuntimeError("expert ranks assigned different request slots")
                elif op == "release":
                    cache.release(*args)
                elif op == "commit":
                    cache.commit(*args)
                else:
                    raise ValueError(f"unknown cache event {op}")
            batch = Batch(cache, rows)
            batch.host_ids, batch.allow_capture = ids, allow_capture
            engine.runner.forward(engine._ids(ids), batch)


@contextmanager
def expert_parallel_group():
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise ValueError("--expert-parallel requires two torchrun ranks, one GB10 per host")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    timeout = timedelta(minutes=5)
    rendezvous = dist.rendezvous("env://", timeout=timeout)
    store, rank, world = next(rendezvous)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=world, device_id=device, timeout=timeout)
    control = dist.PrefixStore("gb10infer-ep/", store)
    # Waiting for a new HTTP request may take arbitrarily longer than a GPU collective.
    control.set_timeout(timedelta(days=1))
    rdma_pair = _try_init_rdma(control, rank)
    rdma_mod, rdma = rdma_pair if rdma_pair is not None else (None, None)
    mode = os.environ.get("GB10_EP_MODE", "tp2")
    moe_wire_bf16 = os.environ.get("GB10_MOE_WIRE_DTYPE", "bf16").lower() != "fp32"
    ep = ExpertParallel(control, rank, device, rdma=rdma, rdma_mod=rdma_mod, mode=mode, moe_wire_bf16=moe_wire_bf16)
    try:
        yield ep
    finally:
        if rank == 0:
            ep.send_stop()
        ep.close()
        dist.destroy_process_group()
