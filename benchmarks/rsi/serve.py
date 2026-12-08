"""HTTP adapter for agent-written engines. Also accepts a complete engine implementing the gb10infer step protocol."""

import json
import os
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import torch

from gb10infer.protocol import StepOutput
from gb10infer.server import serve
from gb10infer.tokenization import load_tokenizer


@dataclass
class Pending:
    rid: int
    ids: list
    limit: int
    stops: set
    count: int = 0
    done: bool = False


class BatchEngine:
    """Serve a generator of batched greedy tokens. Queue new arrivals while its current batch is decoding."""

    def __init__(self, backend, options, tokenizer):
        self.backend = backend
        self.model_name = options["served_name"]
        self.max_seqs = options["max_seqs"]
        self.max_len = options["context"]
        self.vocab = options["vocab_size"]
        self.tokenizer = tokenizer
        self.eos = set(options["eos"])
        self.metrics = Counter()
        self.waiting = deque()
        self.batch = []
        self.iterator = None
        self.next_id = 0

    @property
    def has_unfinished(self):
        return bool(self.waiting or self.batch)

    def add_request(self, prompt, params):
        if (params.temperature or not prompt or any(type(t) is not int or not 0 <= t < self.vocab for t in prompt)
                or len(prompt) + params.max_new_tokens > self.max_len):
            raise ValueError("expected greedy decoding and valid input within the campaign context")
        rid = self.next_id
        self.next_id += 1
        stops = set(params.stop_token_ids)
        if not params.ignore_eos:
            stops.update(self.eos)
        self.waiting.append(Pending(rid, prompt, params.max_new_tokens, stops))
        return rid

    def cancel(self, rid):
        for r in self.batch:
            if r.rid == rid:
                r.done = True
        self.waiting = deque(r for r in self.waiting if r.rid != rid)
        if self.batch and all(r.done for r in self.batch):
            self.finish_batch()

    def finish_batch(self):
        it, self.iterator = self.iterator, None
        self.batch = []
        if hasattr(it, "close"):
            it.close()

    @torch.inference_mode()
    def step(self):
        events = []
        try:
            if not self.batch:
                while self.waiting and len(self.batch) < self.max_seqs:
                    r = self.waiting.popleft()
                    if r.limit:
                        self.batch.append(r)
                    else:
                        events.append(StepOutput(r.rid, [], "length"))
                if not self.batch:
                    return events
                self.iterator = iter(self.backend.generate([r.ids for r in self.batch], max(r.limit for r in self.batch)))
            tokens = next(self.iterator)
            if hasattr(tokens, "tolist"):
                tokens = tokens.tolist()
            if len(tokens) != len(self.batch):
                raise ValueError("generate must yield one token or token group per batch row")
            for r, group in zip(self.batch, tokens, strict=True):
                if r.done:
                    continue
                if isinstance(group, int):
                    group = [group]
                if not group:
                    raise ValueError("a live row emitted no tokens")
                emit = []
                reason = None
                for t in group:
                    if type(t) is not int or not 0 <= t < self.vocab:
                        raise ValueError("generated token outside vocabulary")
                    emit.append(t)
                    r.count += 1
                    if t in r.stops or r.count == r.limit:
                        reason = "stop" if t in r.stops else "length"
                        r.done = True
                        break
                events.append(StepOutput(r.rid, emit, reason))
            if all(r.done for r in self.batch):
                self.finish_batch()
        except Exception:
            self.finish_batch()
            self.waiting.clear()
            raise
        return events

    def close(self):
        self.finish_batch()


def main():
    options = json.loads(os.environ["RSI_OPTIONS"])
    model = options["model_path"]
    sys.path.insert(0, "/candidate")
    from engine import build
    with torch.inference_mode():
        backend = build(model, options)
    if hasattr(backend, "add_request"):
        backend.model_name = options["served_name"]
        service = backend
    else:
        service = BatchEngine(backend, options, load_tokenizer(Path(model)))
    serve(service, "127.0.0.1", 8000)


if __name__ == "__main__":
    main()
