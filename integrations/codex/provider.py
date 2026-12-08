"""The text and tool-call subset of Responses used by the local Codex CLI."""

from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from time import time
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from tools import stream_chat


MODEL = stream_chat.MODEL["native"]
CALL_START = "<tool_call>"
CALL = re.compile(r"<tool_call>\s*<function=([\w.-]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>", re.S)


def text_content(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or any(
        part.get("type") not in ("input_text", "output_text", "text") for part in content
    ):
        raise ValueError("此 GB10 配置只接受文本输入和文本工具结果")
    return "\n".join(part["text"] for part in content)


@dataclass
class Tool:
    kind: str
    name: str
    namespace: str | None
    spec: dict


def tool_members(offered):
    for tool in offered:
        if tool["type"] == "namespace":
            for member in tool["tools"]:
                yield tool["name"], member
        else:
            yield None, tool


def qualified(name, namespace):
    return f"{namespace}.{name}" if namespace else name


def tools_for_qwen(offered):
    specs = {}
    for namespace, tool in tool_members(offered):
        kind = tool["type"]
        if kind not in ("function", "custom"):
            raise ValueError(f"本地 Codex 配置不支持的工具类型 {kind}")
        name = tool["name"]
        alias = qualified(name, namespace)
        if kind == "custom":
            parameters = {"type": "object", "required": ["input"],
                          "properties": {"input": {"type": "string", "description": "Complete raw tool input"}}}
        else:
            parameters = tool["parameters"]
        description = tool.get("description", "")
        if name == "apply_patch" and kind == "custom":
            parameters["properties"]["input"]["description"] = (
                "Literal multiline patch with no quotes or Markdown fence. To create a NEW file use "
                "*** Add File: new.txt and prefix each content line with +. For an EXISTING file "
                "use *** Update File: and a bare @@ hunk header. Edit example:\n*** Begin Patch\n"
                "*** Update File: example.py\n@@\n-    return x + 1\n"
                "+    return x * 2\n*** End Patch")
        if alias in specs:
            raise ValueError(f"重复工具名称 {alias}")
        specs[alias] = Tool(kind, name, namespace, {"name": alias, "description": description, "parameters": parameters})
    return specs


def messages_for_qwen(body):
    instructions = [body["instructions"]] if body.get("instructions") else []
    messages = []
    items = body["input"]
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            role, content = item["role"], text_content(item["content"])
            if role in ("developer", "system"):
                instructions.append(content)
            elif role in ("user", "assistant"):
                messages.append({"role": role, "content": content})
            else:
                raise ValueError(f"无法转换消息角色 {role}")
        elif kind in ("function_call", "custom_tool_call"):
            args = (json.loads(item["arguments"]) if kind == "function_call" else {"input": item["input"]})
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant", "content": ""})
            calls = messages[-1].setdefault("tool_calls", [])
            calls.append({"function": {"name": qualified(item["name"], item.get("namespace")), "arguments": args}})
        elif kind in ("function_call_output", "custom_tool_call_output"):
            messages.append({"role": "tool", "content": text_content(item["output"])})
        elif kind != "reasoning":
            raise ValueError(f"无法转换 Responses 输入项 {kind}")
    if instructions:
        messages.insert(0, {"role": "system", "content": "\n\n".join(instructions)})
    return messages


@lru_cache(maxsize=1)
def checkpoint_template():
    def template_error(message):
        raise ValueError(message)

    path = stream_chat.NATIVE_STORE / "snapshots" / stream_chat.REVISION / "chat_template.jinja"
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = template_error
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
    return env.from_string(path.read_text())


def argument_value(raw, field):
    types = field.get("type")
    if types is None:
        types = [option.get("type") for option in field.get("anyOf", field.get("oneOf", []))]
    if isinstance(types, str):
        types = [types]
    if raw == "null" and "null" in types:
        return None
    return raw if not types or "string" in types else json.loads(raw)


def parse_calls(text, specs):
    calls = []
    rest = text.strip()
    while rest:
        match = CALL.match(rest)
        if not match or match[1] not in specs:
            raise ValueError("模型给出了不完整或未声明的工具调用")
        tool = specs[match[1]]
        schema = tool.spec["parameters"]
        args = {}
        params = match[2].strip()
        while params:
            arg = PARAM.match(params)
            if not arg or arg[1] in args:
                raise ValueError(f"{tool.name} 的参数格式有误")
            key = arg[1]
            value = arg[2].removeprefix("\n").removesuffix("\n")
            field = schema.get("properties", {}).get(key, {})
            args[key] = argument_value(value, field)
            params = params[arg.end():].lstrip()
        if set(schema.get("required", [])) - args.keys():
            raise ValueError(f"{tool.name} 缺少必填参数")
        call = {"id": "item_" + uuid4().hex, "call_id": "call_" + uuid4().hex,
                "type": "custom_tool_call" if tool.kind == "custom" else "function_call",
                "status": "completed", "name": tool.name}
        if tool.namespace:
            call["namespace"] = tool.namespace
        if tool.kind == "custom":
            call["input"] = args["input"]
        else:
            call["arguments"] = json.dumps(args, ensure_ascii=False)
        calls.append(call)
        rest = rest[match.end():].lstrip()
    return calls


def native_events(response):
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        obj = json.loads(data)
        if obj.get("error"):
            raise RuntimeError(str(obj["error"]))
        yield obj
    raise RuntimeError("GB10 推理服务的流式连接提前结束")


def tool_position(prefix):
    lines = prefix.split("\n")
    if lines[-1].strip():
        return False
    fence = None
    for line in lines[:-1]:
        match = re.match(r"^ {0,3}([\x60]{3,}|~{3,})(.*)$", line)
        if match and fence is None:
            fence = match[1]
        elif match and match[1].startswith(fence) and not match[2].strip():
            fence = None
    return fence is None


class QwenOutput:
    """Stream prose immediately and retain only a possible tool marker or trailing tool calls."""

    def __init__(self, allow_tools):
        self.allow_tools = allow_tools
        self.text = []
        self.calls = None
        self.pending = ""

    def feed(self, delta, final=False):
        if self.calls is not None:
            self.calls.append(delta)
            return ""
        raw, self.pending = self.pending + delta, ""
        if self.allow_tools:
            index = raw.find(CALL_START)
            while index >= 0:
                if tool_position("".join(self.text) + raw[:index]):
                    self.calls = [raw[index:]]
                    raw = raw[:index]
                    break
                index = raw.find(CALL_START, index + len(CALL_START))
            if self.calls is None and not final:
                for n in range(min(len(raw), len(CALL_START) - 1), 0, -1):
                    if raw.endswith(CALL_START[:n]):
                        raw, self.pending = raw[:-n], raw[-n:]
                        break
        if raw:
            self.text.append(raw)
        return raw


class ResponseStream:
    def __init__(self, send):
        self.send = send
        self.sequence = 0
        self.response = {"id": "resp_" + uuid4().hex, "object": "response", "created_at": int(time()),
                         "model": MODEL, "status": "in_progress", "output": []}

    def event(self, kind, **fields):
        self.send(kind, {"type": kind, "sequence_number": self.sequence, **fields})
        self.sequence += 1

    def generate(self, response, specs):
        self.event("response.created", response=self.response)
        msg_id = "msg_" + uuid4().hex
        message = {"id": msg_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []}
        part = {"type": "output_text", "text": "", "annotations": []}
        where = {"item_id": msg_id, "output_index": 0, "content_index": 0}
        output = QwenOutput(bool(specs))
        text_started = False
        usage, finish = None, None

        def emit_text(delta):
            nonlocal text_started
            if not delta:
                return
            if not text_started:
                if not delta.strip():
                    return
                self.event("response.output_item.added", output_index=0, item=message)
                self.event("response.content_part.added", **where, part=part)
                text_started = True
                delta = "".join(output.text)
            self.event("response.output_text.delta", **where, delta=delta)

        for event in native_events(response):
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                emit_text(output.feed(choice.get("text", "")))
        if usage is None or finish not in ("stop", "length"):
            raise RuntimeError("GB10 推理服务未完整返回结束原因和 token 用量")
        emit_text(output.feed("", final=True))
        if text_started or output.calls is None:
            full = "".join(output.text)
            if not text_started:
                self.event("response.output_item.added", output_index=0, item=message)
                self.event("response.content_part.added", **where, part=part)
                if full:
                    self.event("response.output_text.delta", **where, delta=full)
            part["text"] = full
            message.update(status="incomplete" if finish == "length" else "completed", content=[part])
            self.event("response.output_text.done", **where, text=full)
            self.event("response.content_part.done", **where, part=part)
            self.event("response.output_item.done", output_index=0, item=message)
            self.response["output"].append(message)
        if output.calls is not None and finish == "stop":
            for call in parse_calls("".join(output.calls), specs):
                index = len(self.response["output"])
                field = "arguments" if call["type"] == "function_call" else "input"
                stem = "response.function_call_arguments" if field == "arguments" else "response.custom_tool_call_input"
                self.event("response.output_item.added", output_index=index,
                           item={**call, field: "", "status": "in_progress"})
                self.event(stem + ".delta", output_index=index, item_id=call["id"], delta=call[field])
                self.event(stem + ".done", output_index=index, item_id=call["id"], **{field: call[field]})
                self.event("response.output_item.done", output_index=index, item=call)
                self.response["output"].append(call)
        self.response["usage"] = {"input_tokens": usage["prompt_tokens"], "output_tokens": usage["completion_tokens"],
                                  "total_tokens": usage["total_tokens"]}
        self.response["status"] = "incomplete" if finish == "length" else "completed"
        if finish == "length":
            self.response["incomplete_details"] = {"reason": "max_output_tokens"}
        self.event("response." + self.response["status"], response=self.response)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def json_error(self, status, detail):
        data = json.dumps({"error": {"message": detail}}, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/v1/responses":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8 * 1024**2:
                raise ValueError("invalid request size")
            body = json.loads(self.rfile.read(size))
            if body.get("model") != MODEL or body.get("stream") is not True or body.get("previous_response_id"):
                raise ValueError("本地提供方要求 Qwen3.5-9B、流式请求及完整消息历史")
            specs = tools_for_qwen(body.get("tools", []))
            prompt = checkpoint_template().render(
                messages=messages_for_qwen(body), tools=[{"type": "function", "function": t.spec} for t in specs.values()],
                add_generation_prompt=True, enable_thinking=False)
            data = {"model": MODEL, "prompt": prompt, "max_tokens": body.get("max_output_tokens") or 8192,
                    "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
            request = Request(self.server.backend + "/completions", data=json.dumps(data).encode(),
                              headers={"Content-Type": "application/json"})
            upstream = stream_chat.HTTP.open(request, timeout=600)
        except HTTPError as error:
            with error:
                return self.json_error(error.code, error.read().decode(errors="replace"))
        except (KeyError, ValueError, TypeError, TemplateError) as error:
            return self.json_error(400, str(error))
        except OSError as error:
            return self.json_error(502, str(error))
        with upstream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def send(kind, obj):
                self.wfile.write(f"event: {kind}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            stream = ResponseStream(send)
            try:
                stream.generate(upstream, specs)
            except (BrokenPipeError, ConnectionResetError):
                return
            except (ValueError, KeyError, RuntimeError, OSError) as error:
                stream.response.update(status="failed", error={"code": "server_error", "message": str(error)})
                stream.event("response.failed", response=stream.response)


def server(backend):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.backend = backend
    return httpd
