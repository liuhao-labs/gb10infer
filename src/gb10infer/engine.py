from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sys
import time

import torch

from . import ops
from .cache import Batch, HybridCache, PAGE, pages_for
from .model import ModelRunner, attention_layout, validate_checkpoint
from .protocol import SamplingParams, StepOutput


@dataclass
class Request:
    id: int
    prompt: list
    params: SamplingParams
    stops: set
    rng: object
    output: list = field(default_factory=list)
    draft: list = field(default_factory=list)
    suffix_count: int = 0
    computed: int = 0
    slot: int = -1


@dataclass
class Work:
    req: Request
    ids: list
    prefill: bool
    base: int
    offset: int
    consumed: int = 0
    finished: bool = False
    score_row: int = -1


def sample(logits, request):
    p = request.params
    values = logits.float() / p.temperature
    if 0 < p.top_k < values.numel():
        threshold = values.topk(p.top_k).values[-1]
        values = values.masked_fill(values < threshold, -torch.inf)
    if p.top_p < 1:
        sorted_values, order = values.sort(descending=True)
        probs = sorted_values.softmax(0)
        probs.masked_fill_(probs.cumsum(0) - probs >= p.top_p, 0)
        return order[torch.multinomial(probs, 1, generator=request.rng)].item()
    return torch.multinomial(values.softmax(0), 1, generator=request.rng).item()


def history_continuation(request, limit):
    """Look up the four-token suffix ending at the MTP guesses in committed tokens."""
    if limit <= 0 or not request.draft or request.draft[-1] in request.stops:
        return []
    history = request.output[-4096:]
    prompt_room = 4096 - len(history)
    if prompt_room:
        history = request.prompt[-prompt_room:] + history
    suffix = (history[-4:] + request.draft)[-4:]
    if len(suffix) < 4:
        return []
    # end is exclusive and must leave at least one observed continuation token.
    for end in range(len(history) - 1, 3, -1):
        if history[end - 1] == suffix[-1] and history[end - 4:end] == suffix:
            tail = history[end:end + limit]
            for i, token in enumerate(tail):
                if token in request.stops:
                    return tail[:i + 1]
            return tail
    return []


class Engine:
    """Single-owner text generation. step() may mix ragged prefill and decode."""

    @torch.inference_mode()
    def __init__(self, model, *, max_model_len=4096, max_seqs=8, token_budget=512, chunk_size=256,
                 mtp_depth=4, cache_pages=None, cuda_graphs=True, extension=None, device="cuda:0", expert_parallel=None,
                 defer_gdn=None, draft_vocab_prefix=None, sleep_on_readback=False, fp8="off", adaptive_mtp=False,
                 suffix_draft_tokens=0, mlp_nvfp4=None, mlp_input_scales=None, mtp_w4a16=False,
                 gdn_input_w4a16=False, qwen4_gdn_input="bf16"):
        if (any(type(n) is not int or n < 1 for n in (max_model_len, max_seqs, token_budget, chunk_size))
                or type(mtp_depth) is not int or not 0 <= mtp_depth <= 4):
            raise ValueError("positive capacities and MTP depth 0..4 required")
        if draft_vocab_prefix is None:
            draft_vocab_prefix = 32768 if mtp_depth == 4 else 0
        if defer_gdn is None:
            defer_gdn = mtp_depth == 4
        if type(draft_vocab_prefix) is not int or not 0 <= draft_vocab_prefix < 248320:
            raise ValueError("draft_vocab_prefix must be an integer in [0, 248320)")
        if draft_vocab_prefix and not mtp_depth:
            raise ValueError("a reduced draft vocabulary requires MTP")
        if fp8 not in ("off", "draft", "linear") or (fp8 == "draft" and not mtp_depth):
            raise ValueError("fp8 must be off, draft (requires MTP), or linear")
        if mlp_nvfp4 not in (None, "w4a16", "w4a4") or (mlp_nvfp4 and fp8 != "off"):
            raise ValueError("target NVFP4 MLPs require w4a16 or w4a4 with fp8 off")
        if mlp_input_scales is not None and mlp_nvfp4 != "w4a4":
            raise ValueError("calibrated activation scales require W4A4")
        if mtp_w4a16 and (not mtp_depth or fp8 != "off"):
            raise ValueError("W4A16 draft projections require MTP and fp8 off")
        if gdn_input_w4a16 and fp8 == "linear":
            raise ValueError("target GDN inputs cannot use both W4A16 and FP8")
        if adaptive_mtp and mtp_depth < 3:
            raise ValueError("adaptive MTP requires a depth of 3 or 4")
        if (type(suffix_draft_tokens) is not int or not 0 <= suffix_draft_tokens <= 8
                or (suffix_draft_tokens and not mtp_depth)):
            raise ValueError("suffix drafting requires MTP and accepts 0..8 additional tokens")
        self.suffix_draft_tokens = suffix_draft_tokens
        self.adaptive_mtp = adaptive_mtp
        self.draft_vocab_prefix = draft_vocab_prefix
        self.device = torch.device(device)
        if self.device.type != "cuda" or torch.cuda.get_device_capability(self.device) != (12, 1):
            raise ValueError("Qwen backend requires a GB10 (CUDA compute capability 12.1)")
        self.max_model_len, self.max_seqs = max_model_len, max_seqs
        self.budget, self.chunk, self.depth = token_budget, chunk_size, mtp_depth
        count = max_seqs * pages_for(max_model_len) if cache_pages is None else cache_pages
        if type(count) is not int or count < 1:
            raise ValueError("cache_pages must be a positive integer")
        self.path = Path(model)
        config = json.loads((self.path / "config.json").read_bytes())
        self.model_name = validate_checkpoint(config)
        c = config["text_config"]
        qwen4 = c["model_type"] == "qwen4_moe_text"
        if qwen4_gdn_input not in ("bf16", "fp8", "nvfp4") or (not qwen4 and qwen4_gdn_input != "bf16"):
            raise ValueError("qwen4_gdn_input supports bf16, fp8 and nvfp4 on Qwen4")
        if max_model_len > c["max_position_embeddings"]:
            raise ValueError("context exceeds the model's maximum position")
        moe = qwen4 or c["model_type"] == "qwen3_5_moe_text"
        if moe and (mlp_nvfp4 or (mtp_w4a16 and not qwen4) or fp8 != "off"):
            raise ValueError("35B-A3B loads expert precision from its checkpoint")
        if qwen4 and gdn_input_w4a16:
            raise ValueError("select Qwen4 GDN precision with qwen4_gdn_input")
        if qwen4 and mtp_w4a16 and config["quantization_config"]["quant_method"] == "modelopt":
            raise ValueError("the NVFP4 checkpoint uses a W4A4 draft shortlist; omit mtp_w4a16")
        if expert_parallel is not None and (not qwen4 or config["quantization_config"]["quant_method"] != "compressed-tensors"):
            raise ValueError("expert parallelism requires the Qwen4 W4A16 checkpoint")
        self.expert_parallel = expert_parallel
        self._tokenizer = None
        with torch.cuda.device(self.device):
            verify_depth = mtp_depth + suffix_draft_tokens
            layout = attention_layout(c)
            cache_type = HybridCache if expert_parallel is None else expert_parallel.cache_type
            tp2 = expert_parallel is not None and expert_parallel.is_tp2
            q_heads = c["num_attention_heads"] // 2 if tp2 else c["num_attention_heads"]
            kv_heads = c["num_key_value_heads"] // 2 if tp2 else c["num_key_value_heads"]
            gdn_v_heads = c["linear_num_value_heads"] // 2 if tp2 else c["linear_num_value_heads"]
            self.cache = cache_type(max_seqs, max_model_len, verify_depth, count, self.device, defer_gdn=defer_gdn,
                                     async_upload=sleep_on_readback, long_verify=adaptive_mtp or (moe and mtp_depth == 4),
                                     single_verify=verify_depth + 1 if suffix_draft_tokens else 0,
                                     q_heads=q_heads, kv_heads=kv_heads, gdn_v_heads=gdn_v_heads,
                                     attention_layers=layout.count("full_attention"),
                                     gdn_layers=layout.count("linear_attention"))
            self.cache.expert_parallel = expert_parallel
            if qwen4:
                from .qwen4 import Qwen4Runner
                self.runner = Qwen4Runner(self.path, max_model_len, mtp_depth, self.cache, cuda_graphs,
                                          config, token_budget, draft_vocab_prefix, mtp_w4a16=mtp_w4a16,
                                          gdn_input=qwen4_gdn_input)
            else:
                self.runner = ModelRunner(self.path, max_model_len, mtp_depth, self.cache, cuda_graphs, extension,
                                          fp8=fp8, draft_prefix=draft_vocab_prefix, mtp_w4a16=mtp_w4a16,
                                          gdn_input_w4a16=gdn_input_w4a16, config=config)
            if mlp_nvfp4:
                from .nvfp4 import pack_target_mlps
                pack_target_mlps(self.runner, mlp_nvfp4, mlp_input_scales)
            self.read_event = torch.cuda.Event(blocking=True) if sleep_on_readback else None
            self.host_ids = torch.empty(min(token_budget, max_seqs * (verify_depth + 1)), dtype=torch.long,
                                        device="cpu", pin_memory=True)
        self.waiting, self.active = deque(), OrderedDict()
        self.metrics = Counter()
        self._next_id = 0
        self.closed = False
        self._profile = os.environ.get("GB10_PROFILE_STEPS", "0") == "1"
        self._prof_acc = [0.0, 0.0, 0.0, 0.0, 0]

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from .tokenization import load_tokenizer
            self._tokenizer = load_tokenizer(self.path)
        return self._tokenizer

    def add_request(self, prompt, params=None):
        if self.closed:
            raise RuntimeError("engine is closed")
        p = SamplingParams() if params is None else params
        if not isinstance(p, SamplingParams):
            raise TypeError("params must be SamplingParams")
        ids = self.tokenizer.encode(prompt, add_special_tokens=False) if isinstance(prompt, str) else list(prompt)
        if not ids or any(type(t) is not int or not 0 <= t < self.runner.vocab_size for t in ids):
            raise ValueError("expected a nonempty prompt of valid token IDs")
        limit = len(ids) + p.max_new_tokens
        if limit > self.max_model_len or pages_for(limit) > self.cache.page_count:
            raise ValueError("prompt and requested output exceed context or KV capacity")
        stops = set(p.stop_token_ids)
        if any(not 0 <= t < self.runner.vocab_size for t in stops):
            raise ValueError("stop token outside the model vocabulary")
        if not p.ignore_eos:
            stops.update(self.runner.eos)
        rid, self._next_id = self._next_id, self._next_id + 1
        rng = torch.Generator(device=self.device).manual_seed(p.seed) if p.temperature else None
        self.waiting.append(Request(rid, ids, p, stops, rng))
        return rid

    def cancel(self, request_id):
        req = self.active.pop(request_id, None)
        if req is not None:
            self.cache.release(req.slot)
        else:
            req = next((r for r in self.waiting if r.id == request_id), None)
            if req is None:
                return False
            self.waiting.remove(req)
        self.metrics["cancelled"] += 1
        return True

    @property
    def has_unfinished(self):
        return bool(self.active or self.waiting)

    def _admit(self, events):
        while self.waiting and len(self.active) < self.max_seqs:
            r = self.waiting[0]
            if r.params.max_new_tokens == 0:
                events.append(StepOutput(r.id, [], "length"))
                self.waiting.popleft()
                continue
            slot = self.cache.acquire(len(r.prompt) + r.params.max_new_tokens)
            if slot is None:
                break
            self.waiting.popleft()
            r.slot = slot
            self.active[r.id] = r

    def _schedule(self):
        plan, used = [], 0
        for prefill in (False, True):
            for r in list(self.active.values()):
                if used == self.budget:
                    return plan
                if (r.computed < len(r.prompt)) != prefill:
                    continue
                if prefill:
                    n = min(self.budget - used, self.chunk, len(r.prompt) - r.computed)
                    ids = r.prompt[r.computed:r.computed + n]
                else:
                    ids = [r.output[-1], *r.draft[:self.budget - used - 1]]
                plan.append(Work(r, ids, prefill, r.computed, used))
                used += len(ids)
                self.active.move_to_end(r.id)
        return plan

    def _advance(self, plan, hidden, events, selected=None, need_full_logits=False, allow_capture=True):
        if selected is None:
            selected = []
            for w in plan:
                if not w.prefill:
                    selected.extend(range(w.offset, w.offset + len(w.ids)))
                elif w.base + len(w.ids) == len(w.req.prompt):
                    selected.append(w.offset + len(w.ids) - 1)
        logits = None
        greedy = []
        if selected:
            if len(selected) == len(hidden) and selected[0] == 0 and selected[-1] == len(hidden) - 1:
                sel_hidden = hidden
            elif len(selected) == 1:
                sel_hidden = hidden[selected[0]:selected[0] + 1]
            else:
                sel_hidden = hidden.index_select(0, self._ids(selected))
            if self.expert_parallel is not None and self.expert_parallel.is_tp2:
                logits, greedy_t = self.runner.greedy_and_logits(sel_hidden, need_full_logits,
                                                                 allow_capture=allow_capture)
                greedy = self._read_ids(greedy_t)
            else:
                logits = self.runner.logits(sel_hidden)
                greedy = self._read_ids(logits.argmax(-1))
        cursor, commits, lengths = 0, [], []
        for w in plan:
            r, n = w.req, len(w.ids)
            w.consumed = n if w.prefill else 1
            pending_prefill = w.prefill and w.base + n < len(r.prompt)
            count = 0 if pending_prefill else (1 if w.prefill else n)
            emitted, reason = [], None
            for i in range(count):
                t = greedy[cursor + i] if not r.params.temperature else sample(logits[cursor + i], r)
                emitted.append(t)
                accepted = not w.prefill and i + 1 < n and t == w.ids[i + 1]
                if accepted:
                    w.consumed += 1
                    self.metrics["accepted_draft_tokens"] += 1
                if t in r.stops:
                    reason = "stop"
                elif len(r.output) + len(emitted) == r.params.max_new_tokens:
                    reason = "length"
                if reason or not accepted:
                    break
            if emitted:
                w.score_row = cursor + len(emitted) - 1
            cursor += count
            r.output.extend(emitted)
            r.computed += w.consumed
            if r.suffix_count:
                neural = len(r.draft) - r.suffix_count
                self.metrics["verified_suffix_tokens"] += max(0, n - 1 - neural)
                self.metrics["accepted_suffix_tokens"] += max(0, w.consumed - 1 - neural)
                r.suffix_count = 0
            r.draft.clear()
            w.finished = reason is not None
            if not w.prefill and n > 1:
                self.metrics["verified_draft_tokens"] += n - 1
                if not w.finished:
                    commits.append(r.slot)
                    lengths.append(w.consumed)
            if emitted:
                events.append(StepOutput(r.id, emitted, reason))
        self.cache.commit(commits, lengths)
        return logits if self.draft_vocab_prefix else None

    def _draft(self, plan, target_hidden, target_logits):
        live = [w for w in plan if not w.finished and w.req.params.max_new_tokens - len(w.req.output) > 1]
        if not live:
            return
        rows, shifted, indices, ends = [], [], [], []
        for w in live:
            r, n = w.req, w.consumed
            rows.append((r.slot, w.base, n, False))
            if w.prefill:
                shifted.extend(r.prompt[w.base + 1:w.base + n + 1])
                if r.computed == len(r.prompt):
                    shifted.append(r.output[-1])
            else:
                # The input at each accepted position is paired with the next actual token.
                shifted.extend(r.output[-n:])
            indices.extend(range(w.offset, w.offset + n))
            ends.append(len(shifted) - 1)
        ready_work = [(w, end) for w, end in zip(live, ends) if w.req.computed >= len(w.req.prompt)]
        ready = [(w.req, end) for w, end in ready_work]
        ready_indices = [i for _, i in ready]
        score_rows = [w.score_row for w, _ in ready_work]
        draft_depth = self.depth
        if self.adaptive_mtp:
            verified = sum(len(w.ids) - 1 for w, _ in ready_work if not w.prefill)
            accepted = sum(w.consumed - 1 for w, _ in ready_work if not w.prefill)
            if verified < max(1, 2 * len(ready)) or 10 * accepted < 9 * verified:
                draft_depth = min(2, self.depth)
        tp2 = self.expert_parallel is not None and self.expert_parallel.is_tp2
        fast_unroll = (
            tp2
            and draft_depth > 1
            and bool(ready)
            and all(
                r.params.max_new_tokens - len(r.output) - 1 >= draft_depth
                and r.computed + draft_depth < self.max_model_len
                and r.computed + draft_depth <= self.cache.reserved[r.slot] * PAGE
                for r, _ in ready
            )
        )
        t_di0 = time.perf_counter() if self._profile else 0.0
        if tp2:
            allow_cap = self.runner.can_capture()
            ready_slots = [r.slot for r, _ in ready] if fast_unroll else ()
            ready_pos = [r.computed for r, _ in ready] if fast_unroll else ()
            self.expert_parallel.submit_draft_init(
                rows, shifted, indices, ready_indices, score_rows, allow_cap, bool(ready and draft_depth > 0),
                unroll_depth=draft_depth if fast_unroll else 0,
                ready_slots=ready_slots, ready_pos=ready_pos)
            if len(indices) == len(target_hidden) and indices[0] == 0 and indices[-1] == len(target_hidden) - 1:
                cond = target_hidden
            elif indices and indices[-1] - indices[0] + 1 == len(indices):
                cond = target_hidden[indices[0]:indices[-1] + 1]
            else:
                cond = target_hidden.index_select(0, self._ids(indices))
            batch = Batch(self.cache, rows, draft=True)
            batch.allow_capture = allow_cap
            dh = self.runner.forward(self._ids(shifted), batch, cond)
        else:
            cond = target_hidden.index_select(0, self._ids(indices))
            dh = self.runner.forward(self._ids(shifted), Batch(self.cache, rows, draft=True), cond)
        candidates = None
        if ready and self.draft_vocab_prefix:
            # In tp2 mode, target_logits on rank 0 holds vocab [0:124160] (or full vocab if sampled).
            local_logits = target_logits[:, :self.runner.vocab_split] if (tp2 and target_logits.shape[1] == self.runner.vocab_size) else target_logits
            candidates = ops.draft_candidates(local_logits, self._ids(score_rows), self.draft_vocab_prefix)
        if self._profile:
            torch.cuda.synchronize()
            t_dt0 = time.perf_counter()
            self._prof_acc[2] += t_dt0 - t_di0
        if fast_unroll:
            if len(ready_indices) == 1:
                last = dh[ready_indices[0]:ready_indices[0] + 1]
            elif len(ready_indices) == len(dh) and ready_indices[0] == 0 and ready_indices[-1] == len(dh) - 1:
                last = dh
            else:
                last = dh.index_select(0, self._ids(ready_indices))
            step_batches = Batch.make_draft_steps(self.cache, ready_slots, ready_pos, draft_depth - 1)
            proposals_t = self.runner.propose_unrolled_parallel(
                last, candidates, self.draft_vocab_prefix, step_batches, draft_depth, allow_capture=allow_cap)
            all_props = self._read_ids(proposals_t.reshape(-1))
            for idx, (r, _) in enumerate(ready):
                limit = min(draft_depth, r.params.max_new_tokens - len(r.output) - 1)
                base_p = idx * draft_depth
                for s in range(limit):
                    tok = all_props[base_p + s]
                    r.draft.append(tok)
                    self.metrics["proposed_draft_tokens"] += 1
                    if self.adaptive_mtp and s >= 2:
                        self.metrics["proposals_beyond_two"] += 1
                    if tok in r.stops:
                        break
        else:
            for step in range(draft_depth):
                if not ready:
                    break
                last = dh.index_select(0, self._ids([i for _, i in ready]))
                if tp2:
                    proposals = self._read_ids(self.runner.propose_parallel(last, candidates, self.draft_vocab_prefix))
                else:
                    proposals = self._read_ids(self.runner.propose(last, candidates, self.draft_vocab_prefix))
                next_rows, next_ids, continue_at, requests = [], [], [], []
                for i, ((r, _), token) in enumerate(zip(ready, proposals)):
                    r.draft.append(token)
                    if (step + 1 < min(draft_depth, r.params.max_new_tokens - len(r.output) - 1)
                            and token not in r.stops):
                        next_rows.append((r.slot, r.computed + step, 1, False))
                        next_ids.append(token)
                        continue_at.append(i)
                        requests.append(r)
                self.metrics["proposed_draft_tokens"] += len(ready)
                if self.adaptive_mtp and step >= 2:
                    self.metrics["proposals_beyond_two"] += len(ready)
                if not requests:
                    break
                keep_list = continue_at if len(requests) != len(ready) else None
                if tp2:
                    allow_cap = self.runner.can_capture()
                    self.expert_parallel.submit_draft_step(next_rows, next_ids, keep_list, allow_cap)
                if keep_list is not None:
                    keep = self._ids(keep_list)
                    if candidates is not None:
                        candidates = candidates.index_select(0, keep)
                    prev = last.index_select(0, keep)
                else:
                    prev = last
                batch = Batch(self.cache, next_rows, draft=True)
                if tp2:
                    batch.allow_capture = allow_cap
                dh = self.runner.forward(self._ids(next_ids), batch, prev)
                ready = [(r, i) for i, r in enumerate(requests)]
        if self._profile:
            torch.cuda.synchronize()
            self._prof_acc[3] += time.perf_counter() - t_dt0
        if self.suffix_draft_tokens and len(self.active) == 1 and ready_work:
            r = ready_work[0][0].req
            room = min(self.budget, r.params.max_new_tokens - len(r.output)) - len(r.draft) - 1
            tail = history_continuation(r, min(room, self.suffix_draft_tokens))
            r.draft.extend(tail)
            r.suffix_count = len(tail)
            self.metrics["proposed_draft_tokens"] += len(tail)
            self.metrics["proposed_suffix_tokens"] += len(tail)

    def _ids(self, items):
        return self.cache.upload(items, torch.long)

    def _read_ids(self, ids):
        if self.host_ids is None or len(ids) > len(self.host_ids):
            return ids.tolist()
        host = self.host_ids[:len(ids)]
        if self.read_event is not None:
            host.copy_(ids, non_blocking=True)
            self.read_event.record()
            self.read_event.synchronize()
        else:
            host.copy_(ids, non_blocking=False)
        return host.tolist()

    @torch.inference_mode()
    def step(self):
        if self.closed:
            raise RuntimeError("engine is closed")
        with torch.cuda.device(self.device):
            events = []
            try:
                self._admit(events)
                plan = self._schedule()
                if not plan:
                    return events
                rows = [(w.req.slot, w.base, len(w.ids), not w.prefill and len(w.ids) > 1) for w in plan]
                ids = [t for w in plan for t in w.ids]
                selected = []
                need_full_logits = False
                for w in plan:
                    if not w.prefill:
                        selected.extend(range(w.offset, w.offset + len(w.ids)))
                        if w.req.params.temperature:
                            need_full_logits = True
                    elif w.base + len(w.ids) == len(w.req.prompt):
                        selected.append(w.offset + len(w.ids) - 1)
                        if w.req.params.temperature:
                            need_full_logits = True
                allow_cap = self.runner.can_capture()
                if self.expert_parallel is not None:
                    if self.expert_parallel.is_tp2:
                        self.expert_parallel.submit_target(self.cache, rows, ids, selected, need_full_logits, allow_cap)
                    else:
                        self.expert_parallel.submit(self.cache, rows, ids, allow_cap)
                t_step0 = time.perf_counter() if self._profile else 0.0
                batch = Batch(self.cache, rows)
                batch.host_ids = ids
                batch.allow_capture = allow_cap
                t0 = time.perf_counter() if self._profile else 0.0
                hidden = self.runner.forward(self._ids(batch.host_ids), batch)
                if self._profile:
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    dt_t = t1 - t0
                    self._prof_acc[0] += dt_t
                target_logits = self._advance(plan, hidden, events, selected, need_full_logits,
                                              allow_capture=allow_cap)
                if self._profile:
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    dt_lm = t2 - t1
                    self._prof_acc[1] += dt_lm
                if self.depth:
                    self._draft(plan, hidden, target_logits)
                if self._profile:
                    dt_tot = (time.perf_counter() - t_step0) * 1000
                    if dt_tot > 120.0:
                        print(f"[SPIKE tot={dt_tot:.1f}ms seqs={len(plan)} toks={len(ids)} "
                              f"t={dt_t*1000:.1f} lm={dt_lm*1000:.1f} rows={rows[:3]} "
                              f"g={len(self.runner.graphs)}/{len(getattr(self.runner,'_greedy_graphs',{}))}/{len(getattr(self.runner,'_draft_tail_graphs',{}))}]",
                              file=sys.stderr, flush=True)
                    self._prof_acc[4] += 1
                    if self._prof_acc[4] % 50 == 0:
                        n = self._prof_acc[4]
                        print(f"[PROFILE n={n} seqs={len(plan)} toks={len(ids)}] "
                              f"target={self._prof_acc[0]*1000/n:.2f}ms "
                              f"lm={self._prof_acc[1]*1000/n:.2f}ms "
                              f"d_init={self._prof_acc[2]*1000/n:.2f}ms "
                              f"d_tail={self._prof_acc[3]*1000/n:.2f}ms", file=sys.stderr, flush=True)
                        self._prof_acc = [0.0, 0.0, 0.0, 0.0, 0]
                for w in plan:
                    if w.finished:
                        self.cache.release(w.req.slot)
                        del self.active[w.req.id]
                self.metrics["target_steps"] += 1
                self.metrics["prefill_tokens"] += sum(len(w.ids) for w in plan if w.prefill)
                self.metrics["partial_prompt_chunks"] += sum(w.prefill and w.req.computed < len(w.req.prompt) for w in plan)
                self.metrics["mixed_steps"] += int(any(w.prefill for w in plan) and any(not w.prefill for w in plan))
                self.metrics["output_tokens"] += sum(len(e.token_ids) for e in events)
                return events
            except Exception:
                for r in list(self.active.values()):
                    self.cache.release(r.slot)
                self.active.clear()
                self.waiting.clear()
                raise

    def generate(self, prompts, params=None):
        if self.has_unfinished:
            raise RuntimeError("use add_request/step when serving other requests")
        requests = {}
        try:
            for prompt in prompts:
                requests[self.add_request(prompt, params)] = []
            while self.has_unfinished:
                for event in self.step():
                    requests[event.request_id].extend(event.token_ids)
        finally:
            if self.has_unfinished:
                for rid in requests:
                    self.cancel(rid)
        return list(requests.values())

    def close(self):
        if not self.closed:
            self.closed = True
            self.waiting.clear()
            self.active.clear()
            self.runner = self.cache = None
            self.read_event = self.host_ids = None
