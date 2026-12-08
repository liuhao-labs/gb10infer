#!/usr/bin/env python3
"""在 GB10 上流式体验 Qwen，默认使用 Qwen4-35B-A3B W4A16 四步 MTP。"""

import argparse
from codecs import lookup
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import termios
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


PROJECT = Path(__file__).resolve().parents[1]
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
NATIVE_STORE = Path.home() / "models/qwen3.5-9b-bf16/hf-cache/hub/models--Qwen--Qwen3.5-9B"
QWEN4_REVISION = "ee8dacf40c7a45f43a4ede1843499e99cbfb09b1"
QWEN4_STORE = Path.home() / "models/qwen4-35b-a3b-w4a16-fp8ple"
MODEL = {"qwen4": "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE", "native": "Qwen/Qwen3.5-9B", "tensorfold": "q9"}
LABEL = {"qwen4": "gb10infer · Qwen4-35B-A3B · W4A16 · 四步 MTP",
         "native": "gb10infer · Qwen3.5-9B · W4A16 · 四步 MTP", "tensorfold": "TensorFold · q9-q4 · DFlash 树式验证"}
PORT = {"qwen4": 18240, "native": 18181, "tensorfold": 18182}
HTTP = build_opener(ProxyHandler({}))  # All servers listen on loopback.
PASTE_START, PASTE_END = b"\x1b[200~", b"\x1b[201~"


def native_container(name, store, volume):
    return [
        "docker", "run", "--rm", "--init", "--pull=never", "--name", name, "--network", "host",
        "--gpus", "all", "--shm-size", "1g", "-w", "/work",
        "-v", f"{PROJECT}:/project:ro", "-v", f"{store}:/weights:ro", "-v", f"{volume}:/work",
        "-e", "PYTHONPATH=/project/src", "-e", "HF_HUB_OFFLINE=1", "-e", "OMP_NUM_THREADS=2",
        "-e", "MAX_JOBS=2", "-e", "XDG_CACHE_HOME=/work/.cache", "-e", "TRITON_CACHE_DIR=/work/triton",
        "-e", "FLASHINFER_WORKSPACE_BASE=/work", "-e", "CUDA_CACHE_PATH=/work/.nv/ComputeCache",
    ]


def native_command(port, name):
    store = NATIVE_STORE
    if not (store / "snapshots" / REVISION / "config.json").is_file():
        raise RuntimeError(f"找不到本机 Qwen 权重 {store / 'snapshots' / REVISION}")
    return native_container(name, store, "gb10infer-stream-chat-cache") + [
        "--entrypoint", "sh",
        "local/vllm-qwen35:26.07-xgrammar-0.2.4", "-ec",
        'python3 /project/tools/build_mtp.py /work/ops && exec python3 -m gb10infer serve "$@"',
        "serve", "--model", f"/weights/snapshots/{REVISION}", "--extension", "/work/ops/gb10_mtp.so",
        "--host", "127.0.0.1", "--port", str(port), "--max-model-len", "262144",
        "--max-seqs", "8", "--cache-pages", "21845", "--chunk-size", "256", "--token-budget", "512",
        "--mtp-depth", "4", "--defer-gdn", "--draft-vocab-prefix", "32768",
        "--mlp-nvfp4", "w4a16", "--mtp-w4a16", "--gdn-input-w4a16",
    ]


def qwen4_command(port, name):
    snapshot = QWEN4_STORE / QWEN4_REVISION
    index = snapshot / "model.safetensors.index.json"
    if not index.is_file():
        raise RuntimeError(f"找不到本机 Qwen4 权重 {snapshot}")
    shards = set(json.loads(index.read_bytes())["weight_map"].values())
    missing = sum(not (snapshot / shard).is_file() for shard in shards)
    if missing:
        raise RuntimeError(f"Qwen4 快照还缺 {missing} 个权重分片 · {snapshot}")
    return native_container(name, QWEN4_STORE, "gb10infer-qwen4-cache") + [
        "--entrypoint", "python3", "local/vllm-qwen35:26.07-xgrammar-0.2.4",
        "-m", "gb10infer", "serve", "--model", f"/weights/{QWEN4_REVISION}", "--host", "127.0.0.1",
        "--port", str(port), "--cache-pages", "2978", "--max-model-len", str(2978 * 16), "--max-seqs", "8",
        "--chunk-size", "256", "--token-budget", "512", "--mtp-depth", "4", "--mtp-w4a16",
    ]


def tensorfold_command(port):
    default = Path.home() / "experiments/tensorfold-sharegpt-20261202/repo"
    repo = Path(os.environ.get("TENSORFOLD_DIR", default)).expanduser().resolve()
    return [
        str(repo / "engine-cuda/zig-out/native/bin/tensorfold-native"), "serve", str(repo / "q9-q4"),
        "--name", MODEL["tensorfold"], "--host", "127.0.0.1", "--port", str(port),
        "--parallel", "8", "--context", "262144", "--kv-cache", "fp8", "--max-tokens", "1024",
        "--no-thinking", "--decode-share", "0.5", "--prompt-cache-gib", "0", "--spill-gib", "0",
        "--learn-daily-gib", "0", "--no-update-check", "--drafter", str(repo / "Qwen3.5-9B-DFlash"),
    ]


def systemctl(*args):
    result = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "用户服务管理器不可用")
    return result.stdout.strip()


def unit_state(unit):
    return systemctl("show", "--property=ActiveState", "--value", unit)


def start_service(engine, unit):
    port = PORT[engine]
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            if unit_state(unit) in ("active", "activating"):
                return  # Another client started this unit.
            raise RuntimeError(f"本机端口 {port} 无法使用 · {error}") from error
    command = [
        "systemd-run", "--user", "--quiet", "--collect", "--no-block", "--service-type=exec",
        "--expand-environment=no", f"--unit={unit}", f"--working-directory={PROJECT}",
        "--property=TimeoutStartSec=10min", "--property=TimeoutStopSec=12",
        f"--property=ExecStartPost=/usr/bin/python3 tools/stream_chat.py --engine {engine} --warmup-service",
    ]
    if engine == "qwen4":
        command += qwen4_command(port, f"gb10infer-chat-{os.getuid()}-qwen4")
    elif engine == "native":
        command += native_command(port, f"gb10infer-chat-{os.getuid()}-native")
    else:
        command += ["--setenv=TENSORFOLD_MEMORY_RESERVE_GIB=36", "--setenv=TF_QWEN_KV_PAGES=256",
                    "--setenv=TF_MTP_FIXED_HOLD=1", "--property=UnsetEnvironment=TF_NO_TREES"]
        command += tensorfold_command(port)
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode and unit_state(unit) not in ("active", "activating"):
        raise RuntimeError(f"启动 {unit} 失败 · {result.stderr.strip()}")


def connect(engine):
    unit = f"gb10infer-chat-{engine}.service"
    state = unit_state(unit)
    if state != "active":
        if state != "activating":
            start_service(engine, unit)
        print(f"正在加载并预热 {LABEL[engine]}…", file=sys.stderr, flush=True)
        deadline = time.monotonic() + 610
        while time.monotonic() < deadline:
            state = unit_state(unit)
            if state == "active":
                break
            if state != "activating":
                raise RuntimeError(f"服务启动失败，可查看 journalctl --user -u {unit} -n 20")
            time.sleep(0.5)
        else:
            raise RuntimeError(f"等待 {unit} 就绪超时")
    print(f"已连接 {LABEL[engine]}", file=sys.stderr, flush=True)
    return f"http://127.0.0.1:{PORT[engine]}/v1"


def warmup_service(engine):
    url = f"http://127.0.0.1:{PORT[engine]}/v1"
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        try:
            with HTTP.open(url + "/models", timeout=2) as response:
                if MODEL[engine] not in [m["id"] for m in json.load(response)["data"]]:
                    raise RuntimeError(f"端口 {PORT[engine]} 上的模型与 {MODEL[engine]} 不符")
            break
        except (URLError, TimeoutError, ConnectionError):
            time.sleep(0.5)
    else:
        raise RuntimeError("等待模型加载超时")
    warmup = [{"role": "user", "content": "请用两句话介绍二分查找。"}]
    with request(url, MODEL[engine], warmup, 16, stream=False) as response:
        response.read()


def stop_service(engine):
    unit = f"gb10infer-chat-{engine}.service"
    if unit_state(unit) != "inactive":
        systemctl("stop", unit)
    print(f"{LABEL[engine]} 已停止", file=sys.stderr)


def request(url, model, messages, max_tokens, stream):
    payload = dict(model=model, messages=messages, temperature=0, max_tokens=max_tokens, stream=stream)
    if stream:
        payload["stream_options"] = {"include_usage": True}
    req = Request(url + "/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        return HTTP.open(req, timeout=300)
    except HTTPError as error:
        raise RuntimeError(f"HTTP {error.code} · {error.read().decode(errors='replace')}") from error


def reply(url, model, messages, max_tokens):
    pieces = []
    first_visible = None
    tokens = None
    finish_reason = None
    start = time.perf_counter()
    with request(url, model, messages, max_tokens, stream=True) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                tokens = event["usage"]["completion_tokens"]
            for choice in event.get("choices", []):
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                text = choice["delta"].get("content")
                if text:
                    if first_visible is None:
                        first_visible = time.perf_counter() - start
                    print(text, end="", flush=True)
                    pieces.append(text)
        else:
            raise RuntimeError("流式连接提前结束")
    elapsed = time.perf_counter() - start
    print(flush=True)
    if tokens is None:
        raise RuntimeError("服务未返回输出 token 数")
    latency = f"{first_visible * 1000:.0f} ms" if first_visible is not None else "无可见文本"
    limit = "（已到输出上限）" if finish_reason == "length" else ""
    print(f"首段可见 {latency}  ·  输出 {tokens} token{limit}  ·  端到端 {tokens / elapsed:.2f} t/s",
          file=sys.stderr, flush=True)
    return "".join(pieces)


def show_resources():
    loads = ", ".join(f"{load:.2f}" for load in os.getloadavg())
    print(f"CPU 负载（1、5、15 分钟）{loads}，逻辑核数 {os.cpu_count()}", flush=True)
    for command in (["free", "-h"], ["nvidia-smi", "--query-gpu=name,utilization.gpu", "--format=csv"]):
        try:
            subprocess.run(command, check=True)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"{command[0]} · {error}", file=sys.stderr)


@contextmanager
def terminal_input(stream):
    # Linux N_TTY otherwise erases just one byte when backspacing a Chinese character.
    if not stream.isatty() or lookup(stream.encoding or "utf-8").name != "utf-8":
        yield
        return
    original = termios.tcgetattr(stream)
    iutf8 = getattr(termios, "IUTF8", 0x4000)  # Linux UAPI flag, missing in some Python builds.
    editing = original.copy()
    editing[0] |= iutf8
    termios.tcsetattr(stream, termios.TCSANOW, editing)
    bracketed = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    try:
        if bracketed:
            print("\x1b[?2004h", end="", flush=True)
        yield
    finally:
        if bracketed:
            with suppress(OSError):
                print("\x1b[?2004l", end="", flush=True)
        with suppress(termios.error, OSError):  # The SSH terminal may already be gone.
            termios.tcsetattr(stream, termios.TCSANOW, original)


def input_block(source):
    """Read one Enter outside a bracketed paste, preserving newlines inside it."""
    line = source.readline()
    if not line:
        return None, False
    result = bytearray()
    inside = pasted = False
    while True:
        before, marker, after = line.partition(PASTE_END if inside else PASTE_START)
        if marker:
            pasted = True
            result.extend(before)
            inside = not inside
            line = after
        elif not inside:
            result.extend(before.removesuffix(b"\n"))
            return bytes(result), pasted
        else:
            result.extend(before)
            line = source.readline()
            if not line:
                return None, True


def question_bytes(source):
    raw, pasted = input_block(source)
    if pasted or raw is None or raw.strip() != b"/paste":
        return raw, pasted
    print("粘贴多行内容，另起一行输入 /send 发送。", file=sys.stderr, flush=True)
    lines = []
    while True:
        line, pasted = input_block(source)
        if line is None:
            return None, True
        if not pasted and line == b"/send":
            return b"\n".join(lines), True
        lines.append(line)


def chat(url, engine, max_tokens):
    print("请输入问题。/new 清空对话，/status 查看本机资源，/exit 离开，/stop 释放模型。", file=sys.stderr)
    history = []
    while True:
        print("\n你 › ", end="", flush=True)
        raw, pasted = question_bytes(sys.stdin.buffer)
        if raw is None:
            return
        try:
            question = raw.decode(sys.stdin.encoding or "utf-8")
        except UnicodeDecodeError:
            print("输入含有无法解码的字符，请重新输入。", file=sys.stderr)
            continue
        command = None if pasted else question.strip()
        if command == "/exit":
            return
        if command == "/stop":
            stop_service(engine)
            return
        if command == "/new":
            history.clear()
            continue
        if command == "/status":
            show_resources()
            continue
        if not question.strip():
            continue
        messages = history + [{"role": "user", "content": question}]
        try:
            answer = reply(url, MODEL[engine], messages, max_tokens)
        except KeyboardInterrupt:
            print("\n已取消本次回复。", file=sys.stderr)
            continue
        except (OSError, RuntimeError, ValueError) as error:
            print(f"\n请求失败 · {error}", file=sys.stderr)
            continue
        history = messages + [{"role": "assistant", "content": answer}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="直接提问，省略时进入多轮对话")
    parser.add_argument("--engine", choices=MODEL, default="qwen4", help="选择引擎（默认 Qwen4-35B-A3B）")
    parser.add_argument("--max-tokens", type=int, default=1024, help="每次回复最多生成的 token 数（默认 1024）")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--stop", action="store_true", help="停止所选引擎的后台服务并释放模型")
    actions.add_argument("--warmup-service", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stop:
        stop_service(args.engine)
        return
    if args.warmup_service:
        warmup_service(args.engine)
        return
    if not 0 < args.max_tokens < 262144:
        parser.error("--max-tokens 应在 1 到 262143 之间")
    prompt = args.prompt
    try:
        if prompt is None and not sys.stdin.isatty():
            prompt = sys.stdin.buffer.read().decode(sys.stdin.encoding or "utf-8").strip()
        if prompt is not None:
            prompt.encode("utf-8")
    except UnicodeError:
        parser.error("问题中含有无法解码的字符，请重新输入")
    if prompt is not None and not prompt.strip():
        parser.error("请输入问题")
    url = connect(args.engine)
    if prompt is None:
        with terminal_input(sys.stdin):
            chat(url, args.engine, args.max_tokens)
    else:
        reply(url, MODEL[args.engine], [{"role": "user", "content": prompt}], args.max_tokens)


if __name__ == "__main__":
    def exit_on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGHUP, exit_on_signal)
    signal.signal(signal.SIGTERM, exit_on_signal)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
