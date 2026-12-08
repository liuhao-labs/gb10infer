"""Integration tests using the real text checkpoint; set GB10_TEST_MODEL to opt in."""

import json
import os
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gb10infer import Engine, SamplingParams
from gb10infer.engine import history_continuation
from gb10infer.server import make_server


class HistoryDraft(unittest.TestCase):
    def test_tail_uses_observed_tokens_and_honors_stop_and_budget(self):
        r = SimpleNamespace(prompt=[1, 2, 3, 4, 5, 6, 7], output=[1, 2], draft=[3, 4], stops=set())
        self.assertEqual(history_continuation(r, 6), [5, 6, 7, 1, 2])
        self.assertEqual(history_continuation(r, 1), [5])
        r.stops = {6}
        self.assertEqual(history_continuation(r, 6), [5, 6])
        r.stops = {4}
        self.assertEqual(history_continuation(r, 6), [])
        r.draft = [3, 8]
        self.assertEqual(history_continuation(r, 6), [])


@unittest.skipUnless(os.environ.get("GB10_TEST_MODEL"), "set GB10_TEST_MODEL to the local BF16 checkpoint")
class EngineIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Engine(os.environ["GB10_TEST_MODEL"], max_model_len=1024, max_seqs=2, chunk_size=16,
                       token_budget=32, mtp_depth=4, extension=os.environ.get("GB10_TEST_EXTENSION"),
                       defer_gdn=True, draft_vocab_prefix=0, sleep_on_readback=True)
        cls.e.depth = 2
        cls.prompts = []
        for text in ("用两句话解释为什么二分查找要求数组有序。",
                     "Write a Python function that computes the triangular number of n."):
            s = cls.e.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                                    add_generation_prompt=True, enable_thinking=False)
            cls.prompts.append(cls.e.tokenizer.encode(s, add_special_tokens=False))

    def tearDown(self):
        if self.e.closed:
            return
        self.assertFalse(self.e.has_unfinished)
        self.assertEqual(self.e.cache.available, self.e.cache.page_count)
        self.assertEqual(len(set(self.e.cache.free_pages)), self.e.cache.page_count)

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    def test_forced_accept_reject_and_chunk_invariance(self):
        e = self.e
        p = SamplingParams(max_new_tokens=9, ignore_eos=True)
        e.depth, e.chunk = 0, 32
        try:
            gold = e.generate(self.prompts, p)
        finally:
            e.depth, e.chunk = 2, 7
        ids = [e.add_request(prompt, p) for prompt in self.prompts]
        outputs = {rid: [] for rid in ids}
        def step():
            for z in e.step():
                outputs[z.request_id].extend(z.token_ids)
        # Exercise different rejection offsets inside one verifier batch.
        try:
            while any(not outputs[rid] for rid in ids):
                step()
            self.assertEqual([outputs[i] for i in ids], [x[:1] for x in gold])
            e.active[ids[0]].draft = [(gold[0][1] + 1) % 248320, gold[0][2]]
            e.active[ids[1]].draft = gold[1][1:3]
            step()
            self.assertEqual(outputs[ids[0]], gold[0][:2])
            self.assertEqual(outputs[ids[1]], gold[1][:4])
            self.assertEqual([e.active[i].computed for i in ids],
                             [len(self.prompts[0]) + 1, len(self.prompts[1]) + 3])
            e.active[ids[0]].draft = [gold[0][2], (gold[0][3] + 1) % 248320]
            step()
            self.assertEqual(outputs[ids[0]], gold[0][:4])
            while e.has_unfinished:
                step()
            self.assertEqual(list(outputs.values()), gold)
        finally:
            for rid in ids:
                e.cancel(rid)
            e.chunk = 16

    def test_mixed_batch_cancel_and_slot_reuse(self):
        e = self.e
        p = SamplingParams(max_new_tokens=7, ignore_eos=True)
        short = e.add_request(self.prompts[0], p)
        emitted = []
        while not emitted:
            emitted.extend(t for ev in e.step() for t in ev.token_ids)
        long = e.add_request(self.prompts[1] * 4, p)
        before = e.metrics["mixed_steps"]
        e.step()
        self.assertGreater(e.metrics["mixed_steps"], before)
        old_slot = e.active[long].slot
        self.assertTrue(e.cancel(long))
        late = e.add_request(self.prompts[1], p)
        late_ids = []
        for event in e.step():
            if event.request_id == late:
                late_ids.extend(event.token_ids)
        self.assertEqual(e.active[late].slot, old_slot)
        e.cancel(short)
        while e.has_unfinished:
            for event in e.step():
                if event.request_id == late:
                    late_ids.extend(event.token_ids)
        self.assertEqual(late_ids, e.generate([self.prompts[1]], p)[0])

    def test_stopping_sampling_and_validation(self):
        e = self.e
        prompt = self.prompts[0]
        self.assertIn(e.tokenizer.eos_token_id, e.runner.eos)
        arithmetic = e.tokenizer.apply_chat_template([{"role": "user", "content": "1 加 2 等于几？只写数字。"}],
                                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        e.add_request(arithmetic, SamplingParams(max_new_tokens=32))
        events = []
        while e.has_unfinished:
            events.extend(e.step())
        self.assertEqual(events[-1].finish_reason, "stop")
        self.assertIn(events[-1].token_ids[-1], e.runner.eos)
        self.assertEqual(e.generate([prompt], SamplingParams(max_new_tokens=0)), [[]])
        first = e.generate([prompt], SamplingParams(max_new_tokens=1))[0][0]
        self.assertEqual(e.generate([prompt], SamplingParams(max_new_tokens=8, stop_token_ids=[first])), [[first]])
        with self.assertRaises(ValueError):
            e.generate([prompt, []])
        with self.assertRaises(ValueError):
            e.add_request([1] * 1024, SamplingParams(max_new_tokens=1))
        p = SamplingParams(max_new_tokens=6, temperature=.7, top_k=12, top_p=.9, seed=11)
        self.assertEqual(e.generate([prompt], p), e.generate([prompt], p))

    def test_http_stream_and_completions(self):
        with make_server(self.e, "127.0.0.1", 0) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            def post(path, payload):
                data = json.dumps(payload).encode()
                return urlopen(Request(base + path, data=data, headers={"Content-Type": "application/json"}), timeout=120)
            try:
                with urlopen(base + "/health", timeout=5) as response:
                    self.assertEqual(json.load(response)["status"], "ok")
                req = {"messages": [{"role": "user", "content": "用两句话解释为什么二分查找要求数组有序。"}],
                       "max_tokens": 7, "temperature": 0}
                with post("/v1/chat/completions", req) as response:
                    ordinary = json.load(response)
                with post("/v1/chat/completions", dict(req, stream=True, stream_options={"include_usage": True})) as stream:
                    lines = [l.strip()[6:] for l in stream if l.startswith(b"data: ")]
                self.assertEqual(lines.pop(), b"[DONE]")
                chunks = [json.loads(line) for line in lines]
                text = "".join(c.get("delta", {}).get("content", "") for s in chunks for c in s["choices"])
                self.assertEqual(text, ordinary["choices"][0]["message"]["content"])
                self.assertEqual(chunks[-1]["usage"], ordinary["usage"])
                with post("/v1/completions", {"prompt": self.prompts[0], "max_tokens": 0}) as response:
                    self.assertEqual(json.load(response)["choices"][0]["finish_reason"], "length")
                with self.assertRaises(HTTPError) as error:
                    post("/v1/completions", {"prompt": []})
                self.assertEqual(error.exception.code, 400)
            finally:
                server.shutdown()
                thread.join()

    def test_reduced_draft_vocabulary_mixed_limits_and_stop(self):
        e = self.e
        p = SamplingParams(max_new_tokens=11, ignore_eos=True)
        ref = e.generate(self.prompts, p)
        try:
            e.draft_vocab_prefix = 32768
            a = e.add_request(self.prompts[0], SamplingParams(max_new_tokens=3, ignore_eos=True))
            b = e.add_request(self.prompts[1], SamplingParams(max_new_tokens=11, stop_token_ids=[ref[1][5]]))
            out = {a: [], b: []}
            while e.has_unfinished:
                for event in e.step():
                    out[event.request_id].extend(event.token_ids)
            self.assertEqual(out[a], ref[0][:3])
            self.assertEqual(out[b], ref[1][:ref[1].index(ref[1][5]) + 1])
        finally:
            e.draft_vocab_prefix = 0

    def test_reduced_vocabulary_at_each_mtp_depth(self):
        e = self.e
        prompts = [e.tokenizer.encode(", ".join(str(i) for i in range(1, j)) + ",",
                                      add_special_tokens=False) for j in (12, 15)]
        p = SamplingParams(max_new_tokens=13, ignore_eos=True)
        try:
            e.depth = 0
            gold = e.generate(prompts, p)
            e.draft_vocab_prefix = 32768
            for depth in range(1, 5):
                e.depth = depth
                self.assertEqual(e.generate(prompts, p), gold, f"MTP depth {depth}")
        finally:
            e.depth, e.draft_vocab_prefix = 2, 0

    def test_adaptive_mtp_promotes_and_verifies_five_inputs(self):
        e = self.e
        prompt = e.tokenizer.encode("Continue the sequence, one number after another.\n" +
                                    ", ".join(str(i) for i in range(1, 17)) + ",", add_special_tokens=False)
        params = SamplingParams(max_new_tokens=32, ignore_eos=True)
        try:
            e.depth = 0
            expected = e.generate([prompt], params)
            e.depth, e.draft_vocab_prefix = 4, 32768
            e.adaptive_mtp = e.cache.long_verify = True
            before = e.metrics["proposals_beyond_two"]
            self.assertEqual(e.generate([prompt], params), expected)
            self.assertGreater(e.metrics["proposals_beyond_two"], before)
            self.assertTrue(any(not draft and size == 1 and n == 5 and trials
                                for draft, size, n, trials, _ in e.runner.warmed))
        finally:
            e.adaptive_mtp = e.cache.long_verify = False
            e.depth, e.draft_vocab_prefix = 2, 0

    def test_single_suffix_partial_acceptance_and_cache_reuse(self):
        import torch
        e = self.e
        p = SamplingParams(max_new_tokens=16, ignore_eos=True)
        try:
            e.depth = 0
            gold, = e.generate([self.prompts[0]], p)
            e.depth, e.suffix_draft_tokens, e.cache.single_verify = 2, 2, 5

            def neural(hidden, candidates, prefix):
                r, = e.active.values()
                return torch.tensor([gold[len(r.output) + len(r.draft)]], device=hidden.device)

            def tail(r, limit):
                start = len(r.output) + len(r.draft)
                proposal = gold[start:start + limit] if limit > 0 else []
                if start == 3 and len(proposal) == 2:
                    proposal[1] = (proposal[1] + 1) % e.runner.vocab_size
                return proposal

            before = e.metrics.copy()
            with patch.object(e.runner, "propose", neural), patch("gb10infer.engine.history_continuation", tail):
                self.assertEqual(e.generate([self.prompts[0]], p), [gold])
            counters = e.metrics - before
            self.assertGreater(counters["accepted_suffix_tokens"], 0)
            self.assertGreater(counters["verified_suffix_tokens"], counters["accepted_suffix_tokens"])
        finally:
            e.depth, e.suffix_draft_tokens, e.cache.single_verify = 2, 0, 0
        self.assertEqual(e.generate([self.prompts[0]], p), [gold])


if __name__ == "__main__":
    unittest.main()
