"""Terminal input and model reuse regressions; no GPU is required."""

from contextlib import redirect_stderr, redirect_stdout
import io
import os
import pty
import termios
import unittest
from unittest.mock import patch

from tools import stream_chat as client


class StreamChatTests(unittest.TestCase):
    def test_multiline_paste_preserves_one_turn_and_literal_commands(self):
        prompt = "云带规则\n\n    选中两朵云\n/stop\n翻转中间的云"
        for raw in (client.PASTE_START + prompt.encode() + client.PASTE_END + b"\n",
                    b"/paste\n" + prompt.encode() + b"\n/send\n"):
            with (
                self.subTest(raw=raw[:8]),
                io.TextIOWrapper(io.BytesIO(raw + b"/exit\n"), encoding="utf-8") as stdin,
                patch.object(client.sys, "stdin", stdin),
                patch.object(client, "reply", return_value="ok") as reply,
                patch.object(client, "stop_service") as stop,
                redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()),
            ):
                client.chat("local", "native", 16)
                reply.assert_called_once_with("local", client.MODEL["native"], [{"role": "user", "content": prompt}], 16)
                stop.assert_not_called()

    def test_partial_paste_at_eof_is_discarded(self):
        source = io.BytesIO(client.PASTE_START + b"first\nsecond\n")
        self.assertEqual(client.input_block(source), (None, True))

    def test_invalid_line_preserves_chat_and_never_reaches_model(self):
        lines = "记住青竹\n".encode() + b"\xe6\x9f\xa5\xe7\x9c A\n" + "暗号是什么？\n/exit\n".encode()
        stderr = io.StringIO()
        with (
            io.TextIOWrapper(io.BytesIO(lines), encoding="utf-8", errors="surrogateescape") as stdin,
            patch.object(client.sys, "stdin", stdin),
            patch.object(client, "reply", return_value="好") as reply,
            patch.object(client, "stop_service") as stop,
            redirect_stderr(stderr),
            redirect_stdout(io.StringIO()),
        ):
            client.chat("local", "native", 16)
        self.assertEqual(reply.call_count, 2)
        self.assertEqual(reply.call_args.args[2], [
            {"role": "user", "content": "记住青竹"},
            {"role": "assistant", "content": "好"},
            {"role": "user", "content": "暗号是什么？"},
        ])
        self.assertIn("请重新输入", stderr.getvalue())
        stop.assert_not_called()

    def test_backspace_erases_whole_chinese_character_and_restores_tty(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave, encoding="utf-8") as stdin:
            original = termios.tcgetattr(stdin)
            original[0] &= ~getattr(termios, "IUTF8", 0x4000)
            original[6][termios.VERASE] = b"\x7f"
            termios.tcsetattr(stdin, termios.TCSANOW, original)
            with client.terminal_input(stdin):
                os.write(master, "查错".encode() + b"\x7f" + "看\n".encode())
                self.assertEqual(stdin.buffer.readline(), "查看\n".encode())
            self.assertEqual(termios.tcgetattr(stdin), original)

    def test_default_chat_selects_qwen4_service(self):
        with patch.object(client.sys, "argv", ["stream_chat.py", "--stop"]), patch.object(client, "stop_service") as stop:
            client.main()
        stop.assert_called_once_with("qwen4")

    def test_second_client_reuses_service(self):
        with (
            patch.object(client, "unit_state", side_effect=["inactive", "activating", "active", "active"]),
            patch.object(client, "start_service") as start,
            patch.object(client.time, "sleep"),
            redirect_stderr(io.StringIO()),
        ):
            first_url = client.connect("native")
            self.assertEqual(client.connect("native"), first_url)
        start.assert_called_once_with("native", "gb10infer-chat-native.service")


if __name__ == "__main__":
    unittest.main()
