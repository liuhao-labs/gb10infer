"""Local Codex Responses protocol regressions. These exercise both TUI and exec tool shapes."""

import copy
import io
import json
import unittest

from integrations.codex import provider


TOOL = {"type": "function", "name": "run", "description": "Run a test",
        "parameters": {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}}


def generate(chunks, tools=(), finish="stop"):
    def event(payload):
        return b"data: " + json.dumps(payload).encode() + b"\n\n"

    wire = b"".join(event({"choices": [{"text": s}]}) for s in chunks)
    wire += event({"choices": [{"text": "", "finish_reason": finish}]})
    wire += event({"choices": [], "usage": {"prompt_tokens": 30, "completion_tokens": 9, "total_tokens": 39}})
    events = []
    stream = provider.ResponseStream(lambda kind, obj: events.append((kind, copy.deepcopy(obj))))
    stream.generate(io.BytesIO(wire + b"data: [DONE]\n\n"), provider.tools_for_qwen(tools))
    return stream.response, events


class CodexProviderTests(unittest.TestCase):
    def test_optional_path_and_integer_keep_their_tool_types(self):
        path = {"anyOf": [{"type": "string"}, {"type": "null"}]}
        self.assertEqual(provider.argument_value("/tmp/work", path), "/tmp/work")
        self.assertIsNone(provider.argument_value("null", path))
        self.assertEqual(provider.argument_value("12", {"type": ["integer", "null"]}), 12)

    def test_streams_prose_then_namespaced_call_across_chunk_boundary(self):
        tools = [{"type": "namespace", "name": "functions", "tools": [TOOL]}]
        result, events = generate(["我来检查。\n<tool_", "call>\n<function=functions.run>\n",
                                   "<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"], tools)
        message, call = result["output"]
        self.assertEqual(message["content"][0]["text"], "我来检查。\n")
        self.assertEqual((call["namespace"], call["name"], json.loads(call["arguments"])), ("functions", "run", {"count": 2}))
        self.assertEqual([obj["output_index"] for kind, obj in events if kind == "response.output_item.done"], [0, 1])
        self.assertEqual(result["usage"]["output_tokens"], 9)

    def test_custom_patch_keeps_newlines_and_call_history(self):
        patch = "*** Begin Patch\n*** Add File: test.py\n+    x = 1\n*** End Patch"
        result, _ = generate([f"<tool_call><function=apply_patch><parameter=input>\n{patch}\n"
                              "</parameter></function></tool_call>"], [{"type": "custom", "name": "apply_patch"}])
        call, = result["output"]
        self.assertEqual((call["type"], call["input"]), ("custom_tool_call", patch))
        history = provider.messages_for_qwen({"input": [
            {"role": "user", "content": "edit"}, call,
            {"type": "custom_tool_call_output", "call_id": call["call_id"], "output": "OK"}]})
        self.assertEqual(history[1]["tool_calls"][0]["function"]["arguments"]["input"], patch)
        self.assertEqual(history[-1], {"role": "tool", "content": "OK"})

    def test_example_in_fence_remains_prose(self):
        example = "Example:\n~~~xml\n<tool_call>text</tool_call>\n~~~"
        result, events = generate([example[:20], example[20:]], [TOOL])
        emitted = "".join(obj["delta"] for kind, obj in events if kind == "response.output_text.delta")
        self.assertEqual(emitted, example)
        self.assertEqual([o["type"] for o in result["output"]], ["message"])

    def test_length_limit_never_dispatches_a_partial_call(self):
        result, _ = generate(["<tool_call>\n<function=run>"], [TOOL], finish="length")
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["output"], [])


if __name__ == "__main__":
    unittest.main()
