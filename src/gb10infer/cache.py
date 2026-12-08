"""GPU allocations outlive scheduling steps. Only committed lengths are visible."""

from itertools import accumulate

import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper

from . import ops


PAGE = 16


def pages_for(n):
    return (n + PAGE - 1) // PAGE


class Batch:
    def __init__(self, cache, rows, *, draft=False):
        # (request slot, first absolute position, token count, speculative write)
        self.rows = rows
        self.size = len(rows)
        length = [n for _, _, n, _ in rows]
        offsets = [0, *accumulate(length)]
        total = offsets[-1]
        self.one = max(length) == 1
        self.has_trials = any(trial for *_, trial in rows)
        max_kv = max(pos + n for _, pos, n, _ in rows)
        short_limit = 5 if cache.long_verify and self.has_trials else 4
        if self.size == 1 and (draft or self.has_trials):
            short_limit = max(short_limit, cache.single_verify)
        self.splits = 1 << ((max_kv - 1) // 64).bit_length() if max(length) <= short_limit and max_kv <= 8192 else 0
        slots, trials, positions, addresses, token_slots, pages, page_ends, tails = [], [], [], [], [], [], [0], []
        for slot, pos, n, trial in rows:
            end = pos + n
            cache.extend(slot, end)
            blocks = cache.pages[slot]
            slots.append(slot)
            flags = int(trial)
            if cache.defer_gdn and not draft:
                # bit 0: write a trial, bit 1: previous trace bank, bits 2+: accepted prefix.
                bank = cache.trace_bank[slot]
                flags |= bank << 1 | cache.pending[slot] << 2
                cache.pending[slot] = 0
                if trial:
                    cache.trace_bank[slot] = 1 - bank
            trials.append(flags)
            positions.extend(range(pos, end))
            addresses.extend(blocks[i // PAGE] * PAGE + i % PAGE for i in range(pos, end))
            token_slots.extend([slot] * n)
            if not self.splits:
                pages.extend(blocks[:pages_for(end)])
                page_ends.append(len(pages))
                tails.append((end - 1) % PAGE + 1)
        self.data = cache.upload(offsets + slots + trials + positions + addresses + token_slots, torch.int32)
        self.offsets, self.slots, self.trials, self.positions, self.addresses, self.token_slots = self.data.split(
            (self.size + 1, self.size, self.size, total, total, total))
        self.uniform = length[0] if all(n == length[0] for n in length) else 0
        if not self.splits:
            args = [torch.tensor(a, dtype=torch.int32) for a in (offsets, page_ends, pages, tails)]
            geometry = (*args, cache.q_heads, cache.kv_heads, 256, PAGE)
            options = dict(causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
            try:
                cache.attention.plan(*geometry, **options)
            except RuntimeError as error:
                # FA2 can request a larger split-KV reduction buffer for some ragged prefixes.
                if "Buffer overflow when allocating memory for batch_prefill_tmp_" not in str(error):
                    raise
                cache.attention.plan(*geometry, **options, disable_split_kv=True)

    @classmethod
    def make_draft_steps(cls, cache, ready_slots, ready_pos, steps):
        """Build multiple 1-token-per-seq draft step Batches with a single GPU metadata upload."""
        if steps <= 0:
            return []
        size = len(ready_slots)
        max_kv_all = max(pos + steps for pos in ready_pos)
        if max_kv_all > 8192:
            return [
                cls(cache, [(slot, pos + s, 1, False) for slot, pos in zip(ready_slots, ready_pos)], draft=True)
                for s in range(steps)
            ]
        for slot, pos in zip(ready_slots, ready_pos):
            cache.extend(slot, pos + steps)
        offsets = list(range(size + 1))
        slots_l = list(ready_slots)
        trials_l = [0] * size
        flat = []
        rows_list = []
        splits_list = []
        for s in range(steps):
            rows_s = [(slot, pos + s, 1, False) for slot, pos in zip(ready_slots, ready_pos)]
            rows_list.append(rows_s)
            max_kv = max(pos + s + 1 for pos in ready_pos)
            splits_list.append(1 << ((max_kv - 1) // 64).bit_length())
            positions = [pos + s for pos in ready_pos]
            addresses = [cache.pages[slot][(pos + s) // PAGE] * PAGE + (pos + s) % PAGE
                         for slot, pos in zip(ready_slots, ready_pos)]
            flat.extend(offsets)
            flat.extend(slots_l)
            flat.extend(trials_l)
            flat.extend(positions)
            flat.extend(addresses)
            flat.extend(slots_l)
        packed = cache.upload(flat, torch.int32)
        stride = 6 * size + 1
        batches = []
        for s in range(steps):
            b = cls.__new__(cls)
            b.rows = rows_list[s]
            b.size = size
            b.one = True
            b.has_trials = False
            b.splits = splits_list[s]
            b.uniform = 1
            b.data = packed[s * stride:(s + 1) * stride]
            b.offsets, b.slots, b.trials, b.positions, b.addresses, b.token_slots = b.data.split(
                (size + 1, size, size, size, size, size))
            b._packed_data = packed if s == 0 else None
            batches.append(b)
        return batches


class HybridCache:
    def __init__(self, max_seqs, max_len, depth, page_count, device, *, defer_gdn=False, async_upload=False,
                 long_verify=False, single_verify=0, q_heads=16, kv_heads=4, gdn_v_heads=32,
                 attention_layers=8, gdn_layers=24):
        self.max_seqs, self.device = max_seqs, device
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.gdn_v_heads = gdn_v_heads
        self.gdn_conv_width = gdn_v_heads * 256
        self.async_upload = async_upload
        self.long_verify = long_verify
        self.single_verify = single_verify
        self.defer_gdn = bool(depth and defer_gdn)
        self.trace_bank = [0] * max_seqs
        self.pending = [0] * max_seqs
        self.max_pages = pages_for(max_len)
        self.free_slots = list(reversed(range(max_seqs)))
        self.page_count = page_count
        self.free_pages = list(reversed(range(page_count)))
        self.pages = [[] for _ in range(max_seqs)]
        self.reserved = [0] * max_seqs
        self.available = page_count
        self.table = torch.full((max_seqs, self.max_pages), page_count, dtype=torch.int32, device=device)
        self.scratch_addr = page_count * PAGE
        opt = {"device": device, "dtype": torch.bfloat16}
        self.k = torch.empty((attention_layers + int(depth > 0), page_count + 1, PAGE, kv_heads, 256), **opt)
        self.v = torch.empty_like(self.k)
        self.conv = torch.empty((gdn_layers, max_seqs, 3, self.gdn_conv_width), **opt)
        self.state = torch.empty((gdn_layers, max_seqs, gdn_v_heads, 128, 128), dtype=torch.float32, device=device)
        self.trace_depth = depth + 1 if depth else 0
        records = self.trace_depth * (2 if self.defer_gdn else 1)
        self.delta_trace = torch.empty((gdn_layers, max_seqs, records, gdn_v_heads, 257), dtype=torch.float32, device=device)
        self.conv_trace = torch.empty((gdn_layers, max_seqs, records, self.gdn_conv_width), **opt)
        workspace_mib = 128 if kv_heads <= 2 else 32
        buf = torch.empty(workspace_mib * 1024**2, dtype=torch.uint8, device=device)
        self.attention = BatchPrefillWithPagedKVCacheWrapper(buf, "NHD", backend="fa2")

    def upload(self, values, dtype):
        if self.async_upload:
            host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True)
            return host.to(self.device, non_blocking=True)
        return torch.tensor(values, dtype=dtype, device=self.device)

    def acquire(self, limit):
        count = pages_for(limit)
        if not self.free_slots or self.available < count:
            return None
        slot = self.free_slots.pop()
        self.trace_bank[slot] = self.pending[slot] = 0
        self.reserved[slot] = count
        self.available -= count
        self.conv[:, slot].zero_()
        self.state[:, slot].zero_()
        if hasattr(self, "index_group_done"):
            for layer_done in self.index_group_done:
                layer_done[slot] = 0
        return slot

    def extend(self, slot, end):
        pages = self.pages[slot]
        count = pages_for(end)
        if count > self.reserved[slot]:
            raise RuntimeError("request exceeded reserved KV capacity")
        if count > len(pages):
            new = [self.free_pages.pop() for _ in range(count - len(pages))]
            self.table[slot, len(pages):count] = self.upload(new, torch.int32)
            pages.extend(new)

    def release(self, slot):
        self.available += self.reserved[slot]
        self.reserved[slot] = 0
        self.free_pages.extend(reversed(self.pages[slot]))
        self.pages[slot].clear()
        if hasattr(self, "index_group_done"):
            for layer_done in self.index_group_done:
                layer_done[slot] = 0
        self.free_slots.append(slot)

    def commit(self, slots, lengths):
        if self.defer_gdn:
            for slot, length in zip(slots, lengths):
                self.pending[slot] = length
        elif slots:
            args = self.upload([slots, lengths], torch.int32)
            ops.commit_gdn(self, args[0], args[1])
