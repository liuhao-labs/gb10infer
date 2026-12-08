"""OpenAI-compatible text endpoints backed by one continuous-batching worker."""

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from queue import Empty, Queue
from threading import Lock, Thread
import time
import uuid

from tokenizers.decoders import DecodeStream

from .protocol import SamplingParams


@dataclass(eq=False)
class Stream:
    prompt: list
    params: SamplingParams
    events: Queue = field(default_factory=Queue)
    request_id: int | None = None


class Worker:
    def __init__(self, engine):
        self.engine, self.commands = engine, Queue()
        self._lock, self._closing = Lock(), False
        self.thread = Thread(target=self._run, name="gb10-model", daemon=True)
        self.thread.start()

    def _run(self):
        live = {}
        while True:
            for i in range(max(16, 2 * self.engine.max_seqs)):
                try:
                    cmd, stream = self.commands.get(block=i == 0 and not self.engine.has_unfinished)
                except Empty:
                    break
                if cmd == "close":
                    for rid, s in live.items():
                        self.engine.cancel(rid)
                        s.events.put(RuntimeError("server is shutting down"))
                    return
                if cmd == "add":
                    try:
                        stream.request_id = self.engine.add_request(stream.prompt, stream.params)
                        live[stream.request_id] = stream
                        stream.events.put("admitted")
                    except (ValueError, TypeError, OverflowError) as error:
                        stream.events.put(error)
                elif cmd == "cancel" and stream.request_id in live:
                    self.engine.cancel(stream.request_id)
                    del live[stream.request_id]
            if self.engine.has_unfinished:
                try:
                    for event in self.engine.step():
                        live[event.request_id].events.put(event)
                        if event.finish_reason:
                            del live[event.request_id]
                except Exception as error:
                    for s in live.values():
                        s.events.put(error)
                    live.clear()

    def submit(self, stream):
        with self._lock:
            if self._closing:
                raise RuntimeError("server is shutting down")
            self.commands.put(("add", stream))

    def close(self):
        with self._lock:
            if not self._closing:
                self._closing = True
                self.commands.put(("close", None))
        self.thread.join()


def make_server(engine, host, port):
    tokenizer = engine.tokenizer
    model_name = engine.model_name

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [{"id": model_name, "object": "model",
                                                                  "created": 0, "owned_by": "Qwen"}]})
            elif self.path == "/metrics":
                self.send_json(200, dict(engine.metrics))
            else:
                self.send_json(404, {"error": {"message": "unknown endpoint"}})

        def do_POST(self):
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                return self.send_json(404, {"error": {"message": "unknown endpoint"}})
            chat = self.path == "/v1/chat/completions"
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 8 * 1024**2:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or body.get("model", model_name) != model_name:
                    raise ValueError("unknown model or invalid request")
                # Standard clients include neutral options even when the feature is disabled.
                for key, neutral in (("repetition_penalty", 1.), ("frequency_penalty", 0.),
                                     ("presence_penalty", 0.), ("best_of", 1), ("stop", None)):
                    if body.pop(key, neutral) != neutral:
                        raise ValueError(f"unsupported value for {key}")
                logprobs = body.pop("logprobs", None)
                if logprobs is not None and logprobs is not False:
                    raise ValueError("logprob reporting is not implemented")
                supported = {"model", "stream", "max_tokens", "max_completion_tokens", "temperature",
                             "top_p", "top_k", "seed", "ignore_eos", "stop_token_ids", "n",
                             "stream_options", "messages" if chat else "prompt"}
                if not chat:
                    supported.add("return_token_ids")
                return_ids = body.get("return_token_ids", False)
                if type(return_ids) is not bool:
                    raise ValueError("return_token_ids must be boolean")
                if body.keys() - supported or body.get("n", 1) != 1:
                    raise ValueError("unsupported request field or number of choices")
                if type(body.get("stream", False)) is not bool or not isinstance(body.get("stream_options", {}), dict):
                    raise ValueError("invalid streaming options")
                if chat:
                    messages = body.get("messages")
                    if (not isinstance(messages, list) or not messages or
                        any(not isinstance(m, dict) or not isinstance(m.get("content"), str) or
                            m.get("role") not in ("system", "assistant", "user") for m in messages)):
                        raise ValueError("expected text chat messages")
                    prompt = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                                        add_generation_prompt=True, enable_thinking=False)
                else:
                    prompt = body["prompt"]
                if isinstance(prompt, str):
                    prompt = tokenizer.encode(prompt, add_special_tokens=False)
                if not isinstance(prompt, list):
                    raise ValueError("expected text or one array of token IDs")
                p = SamplingParams(max_new_tokens=body.get("max_completion_tokens", body.get("max_tokens", 64)),
                                   temperature=body.get("temperature", 0), top_k=body.get("top_k", 0),
                                   top_p=body.get("top_p", 1), seed=body.get("seed", 0),
                                   ignore_eos=body.get("ignore_eos", False),
                                   stop_token_ids=body.get("stop_token_ids", []))
                stream = Stream(prompt, p)
                worker.submit(stream)
                admitted = stream.events.get()
                if isinstance(admitted, Exception):
                    raise admitted
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                return self.send_json(400, {"error": {"message": str(error)}})
            except RuntimeError as error:
                return self.send_json(503, {"error": {"message": str(error)}})

            streaming = bool(body.get("stream", False))
            base = {"id": "cmpl-" + uuid.uuid4().hex, "model": model_name, "created": int(time.time())}
            def chunk(choices, **extra):
                obj = {"object": "chat.completion.chunk" if chat else "text_completion",
                       **base, "choices": choices, **extra}
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
            try:
                if streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    if chat:
                        chunk([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
                ids = []
                decoder = DecodeStream(skip_special_tokens=True)
                byte_decode = tokenizer.stream_decoder() if streaming and hasattr(tokenizer, "stream_decoder") else None
                sent_chars = 0
                while True:
                    try:
                        event = stream.events.get(timeout=10)
                    except Empty:
                        if streaming:
                            self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                        continue
                    if isinstance(event, Exception):
                        if streaming:
                            chunk([], error={"message": str(event)})
                            self.wfile.write(b"data: [DONE]\n\n")
                        else:
                            self.send_json(500, {"error": {"message": str(event)}})
                        return
                    ids.extend(event.token_ids)
                    if streaming:
                        if byte_decode:
                            text = byte_decode(event.token_ids, bool(event.finish_reason))
                        else:
                            text = "".join(decoder.step(tokenizer.backend_tokenizer, t) or "" for t in event.token_ids)
                        if event.finish_reason:
                            text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[sent_chars:]
                        sent_chars += len(text)
                        data = {"delta": {"content": text}} if chat else {"text": text}
                        if return_ids:
                            data["token_ids"] = event.token_ids
                        chunk([{"index": 0, **data, "finish_reason": event.finish_reason}])
                    if event.finish_reason:
                        break
                usage = {"prompt_tokens": len(prompt), "completion_tokens": len(ids), "total_tokens": len(prompt) + len(ids)}
                if streaming:
                    if (body.get("stream_options") or {}).get("include_usage"):
                        chunk([], usage=usage)
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    data = {"message": {"role": "assistant", "content": text}} if chat else {"text": text}
                    if return_ids:
                        data["token_ids"] = ids
                    self.send_json(200, {**base, "object": "chat.completion" if chat else "text_completion",
                                         "choices": [{"index": 0, **data, "finish_reason": event.finish_reason}], "usage": usage})
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                worker.commands.put(("cancel", stream))

    class Server(ThreadingHTTPServer):
        request_queue_size = max(16, 2 * engine.max_seqs)

        def server_close(self):
            super().server_close()
            if hasattr(self, "worker"):
                self.worker.close()
                del self.worker

    server = Server((host, port), Handler)
    server.worker = worker = Worker(engine)
    return server


def serve(engine, host, port):
    try:
        with make_server(engine, host, port) as server:
            server.serve_forever()
    finally:
        engine.close()
