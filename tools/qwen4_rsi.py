#!/usr/bin/env python3
"""Run the initialized Qwen4 campaign on the local GPU and restore its chat service afterwards."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import rsi
from stream_chat import HTTP, MODEL, connect, stop_service, unit_state


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Additional options are passed to rsi.py run.")
    parser.add_argument("--campaign", type=Path, default=rsi.DATA / "rsi-runs/qwen4-repeat-prefix")
    args, options = parser.parse_known_args()
    run = args.campaign.expanduser().resolve()
    cfg = rsi.read(run / "config.json")
    if cfg["architecture"]["model_type"] != "qwen4_moe":
        raise ValueError("the local Qwen4 service window requires a Qwen4 campaign")
    with rsi.lock(rsi.DATA / "qwen4-rsi-window.lock"):
        original = unit_state("gb10infer-chat-qwen4.service")
        restore = original in ("active", "activating")
        try:
            if restore:
                stop_service("qwen4")
            command = [sys.executable, str(Path(rsi.__file__)), "run", str(run), *options]
            process = subprocess.Popen(command, start_new_session=True)
            try:
                return process.wait()
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait()
        finally:
            if restore:
                url = connect("qwen4")
                with HTTP.open(url + "/models", timeout=10) as response:
                    if MODEL["qwen4"] not in (m["id"] for m in json.load(response)["data"]):
                        raise RuntimeError(f"unexpected model after restoring {url}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(129))
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
