#!/usr/bin/env python3
"""Develop a model-specific inference backend and evaluate it against a pinned vLLM."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess as sp
import sys
import tempfile
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".cache/gb10infer"
DEFAULT_AGENT = ["codex", "exec", "--ephemeral", "--sandbox", "workspace-write", "-"]
GIT = ["git", "-c", "user.name=Inference RSI", "-c", "user.email=rsi@localhost"]


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def cmd(args, *, cwd=None, data=None, timeout=None):
    p = sp.run(list(map(str, args)), cwd=cwd, text=True, input=data, capture_output=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError((p.stderr or p.stdout or f"{args[0]} exited {p.returncode}")[-5000:])
    return p.stdout.strip()


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(path):
    return {str(f.relative_to(path)): file_hash(f) for f in sorted(path.rglob("*"))
            if f.is_file() and ".cache" not in f.relative_to(path).parts and ".git" not in f.relative_to(path).parts
            and "__pycache__" not in f.relative_to(path).parts}


def mount(src, dst):
    return ["--mount", f"type=bind,src={src},dst={dst},readonly"]


def model_mount(model):
    if model.parent.name == "snapshots":
        return mount(model.parent.parent, "/model_store"), f"/model_store/snapshots/{model.name}"
    return mount(model, "/model"), "/model"


def hardware(gpu):
    return cmd(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"])


def export_reference(image, script, folder, hf):
    folder.mkdir()
    out = cmd(["docker", "run", "--rm", "-i", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
               *mount(script, "/export.py"), "--mount", f"type=bind,src={folder},dst=/prior-art", "--entrypoint",
               "python3", image, "-IB", "/export.py"], data=json.dumps(hf), timeout=120)
    return json.loads(out)


def positive(s):
    i = int(s)
    if i <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return i


def argv_json(value):
    args = json.loads(value)
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise argparse.ArgumentTypeError("expected a JSON array of strings")
    return args


def config_args(p):
    p.add_argument("--model", type=Path, required=True, help="local Hugging Face snapshot")
    p.add_argument("--image", required=True, help="local Docker image with vLLM, PyTorch and the tokenizer")
    p.add_argument("--candidate-image", help="defaults to the reference image")
    p.add_argument("--seed", type=Path, help="start from this local Git repository's HEAD")
    p.add_argument("--tasks", type=Path, default=DATA / "sharegpt-v1/tasks.jsonl")
    p.add_argument("--quality-check", type=Path, help="preregister a trusted offline task-quality grader (default: exact IDs)")
    p.add_argument("--quick", type=positive, default=8)
    p.add_argument("--holdout", type=positive, default=64)
    p.add_argument("--tokens", type=positive, default=256)
    p.add_argument("--concurrencies", default="1,8")
    p.add_argument("--repeats", type=positive, default=3)
    p.add_argument("--context", type=positive, help="defaults to checkpoint max_position_embeddings")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    p.add_argument("--mtp-depth", type=int, default=0)
    p.add_argument("--vllm-spec-extra", type=json.loads, default={}, help="additional vLLM MTP options as a JSON object")
    p.add_argument("--gain-pct", type=float, default=3.0)
    p.add_argument("--startup-seconds", type=positive, default=600)
    p.add_argument("--request-seconds", type=positive, default=180)
    p.add_argument("--vllm-args", type=argv_json, default=[], help="additional vllm serve flags as a JSON array")


def init(a):
    run = a.run
    if run.exists():
        raise ValueError(f"destination already exists: {run}")
    model = a.model.expanduser().resolve(strict=True)
    hf = read(model / "config.json")
    arch = hf.get("text_config", hf)
    context = a.context or arch.get("max_position_embeddings")
    cc = [positive(x) for x in a.concurrencies.split(",")]
    if (len(set(cc)) != len(cc) or max(cc) > min(a.quick, a.holdout) or not context or a.tokens >= context
            or a.mtp_depth < 0 or not math.isfinite(a.gain_pct) or a.gain_pct < 0 or a.repeats < 2):
        raise ValueError("check context, >=2 repeats, positive distinct concurrency levels, split sizes and thresholds")
    if (not isinstance(a.vllm_spec_extra, dict) or (a.vllm_spec_extra and not a.mtp_depth)
            or a.vllm_spec_extra.keys() & {"method", "num_speculative_tokens", "model", "quantization"}):
        raise ValueError("MTP extras require a positive common depth and may not override the model, method or precision")
    reserved = {"model", "served-model-name", "host", "port", "dtype", "max-model-len", "max-num-seqs",
                "generation-config", "override-generation-config", "enable-prefix-caching", "no-enable-prefix-caching",
                "speculative-config", "quantization", "kv-cache-dtype", "tokenizer", "hf-overrides",
                "tensor-parallel-size", "pipeline-parallel-size", "data-parallel-size"}
    for flag in a.vllm_args:
        if flag.startswith("--") and flag[2:].split("=")[0].replace("_", "-") in reserved:
            raise ValueError(f"configure {flag} using the common campaign options")
    run.parent.mkdir(parents=True, exist_ok=True)
    if a.seed and (run == a.seed.resolve() or a.seed.resolve() in run.parents):
        raise ValueError("campaign must live outside its seed checkout")
    tmp = Path(tempfile.mkdtemp(prefix=".rsi-init-", dir=run.parent))
    try:
        harness = tmp / "harness"
        shutil.copytree(ROOT / "benchmarks/rsi", harness, ignore=shutil.ignore_patterns("__pycache__"))
        package = harness / "src/gb10infer"
        package.mkdir(parents=True)
        for name in ("__init__.py", "protocol.py", "tokenization.py", "server.py"):
            shutil.copy2(ROOT / "src/gb10infer" / name, package / name)
        images = [cmd(["docker", "image", "inspect", img, "--format", "{{.Id}}"]) for img in
                  (a.image, a.candidate_image or a.image)]
        reference = export_reference(images[0], harness / "reference.py", tmp / "prior-art", hf)
        model_args, inside = model_mount(model)
        gc = read(model / "generation_config.json") if (model / "generation_config.json").exists() else {}
        eos = gc.get("eos_token_id", arch.get("eos_token_id"))
        if eos is None:
            eos = []
        cfg = dict(id=uuid4().hex, model=str(model), model_path=inside, architecture=hf, hardware=hardware(a.gpu),
                   reference_image=images[0], candidate_image=images[1], model_args=model_args, gpu=a.gpu,
                   served_name="rsi-model", vocab_size=arch["vocab_size"], context=context, eos=eos if isinstance(eos, list) else [eos],
                   dtype=a.dtype, max_seqs=max(cc), mtp_depth=a.mtp_depth, concurrencies=cc, tokens=a.tokens, repeats=a.repeats,
                   gain_pct=a.gain_pct, quick=a.quick, holdout=a.holdout, startup_seconds=a.startup_seconds,
                   request_seconds=a.request_seconds, vllm_args=a.vllm_args, vllm_spec_extra=a.vllm_spec_extra,
                   tasks_sha256=file_hash(a.tasks), reference_versions=reference["versions"])
        rows = []
        with a.tasks.open() as f:
            for i, line in enumerate(f):
                row = json.loads(line)
                # A stable ordinal disambiguates source datasets using duplicate request IDs.
                rows.append({**row, "key": f"{i}/{row.get('id', i)}"})
        data = dict(model=inside, vocab=cfg["vocab_size"], tokens=a.tokens, context=context, count=a.quick+a.holdout, rows=rows)
        out = cmd(["docker", "run", "--rm", "-i", "--network", "none", *model_args, *mount(harness, "/frozen"),
                   "-e", "HF_HUB_OFFLINE=1", "-e", "PYTHONPATH=/frozen/src", "--entrypoint", "python3",
                   images[0], "-B", "/frozen/workload.py"], data=json.dumps(data), timeout=300)
        frozen = json.loads(out)
        save(tmp / "quick.json", frozen[:a.quick])
        save(tmp / "holdout.json", frozen[a.quick:])
        save(tmp / "weights.json", inventory(model))
        save(tmp / "harness.json", inventory(harness))
        save(tmp / "prior-art.json", inventory(tmp / "prior-art"))
        shutil.copy2(__file__, tmp / "supervisor.py")
        cfg["frozen_files"] = {n: file_hash(tmp / n) for n in
                               ("quick.json", "holdout.json", "weights.json", "harness.json", "prior-art.json", "supervisor.py")}
        if a.quality_check:
            shutil.copyfile(a.quality_check, tmp / "quality.py")
            cfg["frozen_files"]["quality.py"] = file_hash(tmp / "quality.py")
        repo = tmp / "seed"
        if a.seed:
            cmd(["git", "clone", "--local", "--no-hardlinks", str(a.seed.resolve(strict=True)), repo])
        else:
            cmd(["git", "init", "-q", repo])
            cmd([*GIT, "commit", "-q", "--allow-empty", "-m", "Start empty inference engine"], cwd=repo)
        cfg["seed"] = cmd(["git", "rev-parse", "HEAD"], cwd=repo)
        save(tmp / "config.json", cfg)
        (tmp / "config.sha256").write_text(file_hash(tmp / "config.json")+"\n")
        (tmp / "rounds").mkdir()
        (tmp / "reference").mkdir()
        save(tmp / "state.json", {"best": None, "pending": None, "rounds": 0, "holdout": None})
        tmp.rename(run)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(f"Initialized {run} ({a.quick} development + {a.holdout} held-out prompts)", flush=True)


def remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("time budget exhausted")
    return left


def rounddir(run, n):
    return run / "rounds" / f"{n:04d}"


def recover(run, state):
    n = state["rounds"]
    if not n or state["pending"] is not None:
        return
    trial = rounddir(run, n)
    if (trial / "decision.json").exists():
        return
    if (trial / "revision.json").exists():
        state["pending"] = n
        save(run / "state.json", state)
    elif (trial / "engine/.git").exists():
        repo = trial / "engine"
        cmd(["git", "add", "-A"], cwd=repo)
        cmd([*GIT, "commit", "--allow-empty", "-qm", f"Recover interrupted trial {n}"], cwd=repo)
        save(trial / "decision.json", {"status": "interrupted", "reason": "recovered unfinished editor checkout"})


@contextmanager
def lock(path):
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another campaign operation owns {path}") from None
        yield


def check(run, cfg):
    if (file_hash(run / "config.json") != (run / "config.sha256").read_text().strip()
            or any(file_hash(run / n) != digest for n, digest in cfg["frozen_files"].items())
            or inventory(run / "harness") != read(run / "harness.json")
            or ("prior-art.json" in cfg["frozen_files"] and inventory(run / "prior-art") != read(run / "prior-art.json"))
            or hardware(cfg["gpu"]) != cfg["hardware"]
            or inventory(Path(cfg["model"])) != read(run / "weights.json")):
        raise ValueError("frozen inputs or target GPU/driver changed; initialize a new campaign")


def run_editor(command, repo, prompt, log, deadline):
    if not command:
        raise ValueError("empty agent command")
    # Hide both scoring splits, golden IDs and previous traces from the editor.
    run = repo.parents[2]
    sandbox = ["bwrap", "--die-with-parent", "--unshare-pid", "--bind", "/", "/", "--proc", "/proc", "--dev", "/dev",
               "--tmpfs", run, "--bind", repo, repo, "--chdir", repo]
    prior = run / "prior-art"
    if prior.is_dir():
        sandbox += ["--ro-bind", prior, prior, "--setenv", "RSI_REFERENCE_SOURCE", str(prior)]
    if Path("/run/docker.sock").exists():
        sandbox += ["--ro-bind", "/dev/null", "/run/docker.sock"]
    with log.open("w") as f:
        p = sp.Popen([*sandbox, "--", *command], stdin=sp.PIPE, stdout=f, stderr=sp.STDOUT,
                     cwd=repo, text=True, start_new_session=True)
        try:
            p.communicate(prompt, timeout=remaining(deadline))
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=3)
                except sp.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        if p.returncode:
            raise RuntimeError(f"editor exit {p.returncode}, see {log}")


def summary(raw):
    result = {}
    for c in sorted({w["c"] for w in raw["waves"]}):
        waves = [w for w in raw["waves"] if w["c"] == c]
        result[str(c)] = {"tps": sum(w["tokens"] for w in waves) / sum(w["seconds"] for w in waves),
                          "trial_tps": [w["tps"] for w in waves],
                          "median_ttft_ms": statistics.median(r["ttft_ms"] for w in waves for r in w["rows"])}
    return result


class EditorFailure(RuntimeError):
    pass


def propose(run, cfg, state, agent, deadline):
    if state["pending"] is not None:
        raise ValueError("previous proposal awaits evaluation; run the campaign to evaluate it")
    n = state["rounds"] + 1
    trial = rounddir(run, n)
    trial.mkdir()
    state["rounds"] = n
    save(run / "state.json", state)
    best = state["best"]
    previous = rounddir(run, n-1) / "decision.json"
    parent = best or 0
    if previous.exists() and read(previous).get("status") in ("error", "incorrect", "interrupted"):
        parent = n-1
    origin = rounddir(run, parent)/"engine" if parent else run/"seed"
    repo = trial / "engine"
    cmd(["git", "clone", "--quiet", "--no-hardlinks", origin, repo])
    reference = run / "reference/quick.json"
    feedback = {"architecture": cfg["architecture"], "options": {k: cfg[k] for k in
                ("dtype", "context", "tokens", "mtp_depth", "max_seqs", "concurrencies", "hardware", "vocab_size")},
                "reference": summary(read(reference)) if reference.exists() else None,
                "reference_versions": cfg.get("reference_versions"), "parent_round": parent, "round": n}
    if previous.exists():
        feedback["last_decision"] = read(previous)
    if best:
        feedback["best_measurement"] = read(rounddir(run, best) / "decision.json")
    diagnostics = rounddir(run, parent) / "profile.json"
    if diagnostics.exists():
        feedback["profile"] = read(diagnostics)
    if parent and reference.exists() and (rounddir(run, parent) / "quick.json").exists():
        feedback["parent_development_comparison"] = compare(read(rounddir(run, parent) / "quick.json"),
                                                            read(reference), cfg["gain_pct"])
    if (run / "prior-art").is_dir():
        feedback["implementation_references"] = ("Inspect the model and operator sources from the exact reference image "
                                                 "in $RSI_REFERENCE_SOURCE. They are read-only in the editor.")
    prompt = (run / "harness/agent.md").read_text()+"\nExperiment and measured feedback\n"+json.dumps(feedback, indent=2)
    save(trial / "edit.json", {"command": agent, "parent": parent, "prompt": prompt})
    print(f"Round {n}: programming agent editing {repo}", flush=True)
    try:
        run_editor(agent, repo, prompt, trial / "agent.log", deadline)
        cmd(["git", "add", "-A"], cwd=repo)
        cmd([*GIT, "commit", "--allow-empty", "-qm", f"RSI trial {n}"], cwd=repo)
        rev = cmd(["git", "rev-parse", "HEAD"], cwd=repo)
        if not (repo / "engine.py").is_file() and not os.access(repo / "serve", os.X_OK):
            raise ValueError("editor must provide engine.py or an executable serve")
    except (sp.TimeoutExpired, KeyboardInterrupt, SystemExit):
        cmd(["git", "add", "-A"], cwd=repo)
        cmd([*GIT, "commit", "--allow-empty", "-qm", f"Preserve partial RSI trial {n}"], cwd=repo)
        save(trial / "decision.json", {"status": "interrupted", "reason": "editor interrupted; continue this checkout"})
        raise
    except Exception as exc:
        save(trial / "decision.json", {"status": "editor_error", "reason": str(exc)})
        raise EditorFailure(str(exc)) from exc
    save(trial / "revision.json", {"commit": rev, "parent_round": parent})
    state["pending"] = n
    save(run / "state.json", state)
    return n


def docker_name(cfg, role):
    return "infer-rsi-" + cfg["id"][:16] + "-" + role


def remove_owned(cfg):
    ids = cmd(["docker", "ps", "-aq", "--filter", "label=gb10infer.rsi="+cfg["id"]]).split()
    if ids:
        cmd(["docker", "rm", "-f", *ids], timeout=40)


def container_args(cfg):
    return ["--label", "gb10infer.rsi="+cfg["id"], "--gpus", f"device={cfg['gpu']}", "--network", "none",
            "--shm-size", "1g", "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1",
            "-e", "VLLM_NO_USAGE_STATS=1", *cfg["model_args"]]


def candidate_args(cfg, source, harness):
    options = {k: cfg[k] for k in ("model_path", "dtype", "max_seqs", "context", "served_name", "vocab_size", "eos",
                                   "mtp_depth", "tokens")}
    entry = "/candidate/serve" if os.access(source / "serve", os.X_OK) else "python3"
    return [*mount(source, "/candidate"), *mount(harness, "/frozen"), "-e", "PYTHONPATH=/candidate/src:/frozen/src",
            "-e", "RSI_OPTIONS="+json.dumps(options), "--entrypoint", entry, cfg["candidate_image"]]


def snapshot(trial):
    rev = read(trial / "revision.json")["commit"]
    path = trial / "snapshot"
    if path.exists():
        shutil.rmtree(path)
    cmd(["git", "clone", "-q", "--no-checkout", "--no-hardlinks", trial / "engine", path])
    cmd(["git", "checkout", "-q", "--detach", rev], cwd=path)
    shutil.rmtree(path / ".git")
    return path


def measure(run, cfg, split, folder, deadline, trial=None):
    ref = trial is None
    print(f"Measuring {'vLLM' if ref else trial.name} on {split}", flush=True)
    name = docker_name(cfg, "engine")
    label = "gb10infer.rsi="+cfg["id"]
    launch = ["docker", "run", "-d", "--name", name, *container_args(cfg)]
    harness = run / "harness"
    if ref:
        launch.extend(["--entrypoint", "vllm", cfg["reference_image"], "serve", cfg["model_path"], "--host", "127.0.0.1",
                       "--port", "8000", "--served-model-name", cfg["served_name"], "--max-model-len", str(cfg["context"]),
                       "--max-num-seqs", str(cfg["max_seqs"]), "--dtype", cfg["dtype"], "--generation-config", "vllm",
                       "--no-enable-prefix-caching"])
        if cfg["mtp_depth"]:
            launch += ["--speculative-config", json.dumps({**cfg.get("vllm_spec_extra", {}),
                                                          "method": "mtp", "num_speculative_tokens": cfg["mtp_depth"]})]
        launch.extend(cfg["vllm_args"])
    else:
        source = snapshot(trial)
        launch += candidate_args(cfg, source, harness)
        if not os.access(source / "serve", os.X_OK):
            launch += ["-B", "/frozen/serve.py"]
    client = ["docker", "run", "--rm", "--name", docker_name(cfg, "scorer"), "--label", label, "-i",
              "--network", "container:"+name, *mount(harness / "http_eval.py", "/http_eval.py"), "--entrypoint",
              "python3", cfg["reference_image"], "-IB", "/http_eval.py"]
    save(folder / f"{split}-commands.json", {"server": launch, "client": client})
    log = folder / f"{split}-server.log"
    err = folder / f"{split}-client.log"
    raw_output = folder / f"{split}-client.out"
    payload = {"config": {k: cfg[k] for k in ("served_name", "startup_seconds", "request_seconds", "concurrencies",
                                              "vocab_size", "tokens", "repeats", "mtp_depth")},
               "rows": read(run / f"{split}.json"), "reference": ref}
    try:
        cmd(launch, timeout=min(60, remaining(deadline)))
        with tempfile.TemporaryFile("w+") as inp, raw_output.open("w") as out, err.open("w") as errors:
            json.dump(payload, inp)
            inp.seek(0)
            with sp.Popen(client, stdin=inp, stdout=out, stderr=errors) as p:
                try:
                    while True:
                        try:
                            p.wait(timeout=min(2., remaining(deadline)))
                            break
                        except sp.TimeoutExpired:
                            if cmd(["docker", "inspect", "-f", "{{.State.Running}}", name], timeout=5) != "true":
                                raise RuntimeError("engine exited")
                    if p.returncode:
                        raise RuntimeError("scorer failed")
                finally:
                    if p.poll() is None:
                        # docker run proxies SIGTERM to the container. Kill the client first
                        # so its context manager cannot wait on a failed server's startup timer.
                        p.kill()
        result = read(raw_output)
        save(folder / f"{split}.json", result)
        raw_output.unlink()
        return result
    except Exception as exc:
        tail = err.read_text()[-1800:] if err.exists() else ""
        if isinstance(exc, TimeoutError):
            raise
        raise RuntimeError(f"{exc}; see {log} and {err}\n{tail}") from exc
    finally:
        with log.open("w") as f:
            sp.run(["docker", "logs", name], stdout=f, stderr=sp.STDOUT, timeout=20)
        remove_owned(cfg)


def compare(raw, reference, gain):
    def indexed(result):
        rows = {}
        for w in result["waves"]:
            for r in w["rows"]:
                key = w["c"], w["repeat"], r["key"]
                if key in rows:
                    raise ValueError("duplicate scored row")
                rows[key] = r["ids"]
        return rows
    actual, expected = indexed(raw), indexed(reference)
    if not expected or expected.keys() != actual.keys():
        raise ValueError("different sets of scored requests")
    mismatched = sum(ids != expected[k] for k, ids in actual.items())
    reference_outputs = {}
    for (c, repeat, key), ids in expected.items():
        reference_outputs.setdefault((c, key), set()).add(tuple(ids))
    unstable = sum(len(values) > 1 for values in reference_outputs.values())
    prefix = 0
    first_error = None
    for k, ids in actual.items():
        want = expected[k]
        match = next((i for i, (x, y) in enumerate(zip(ids, want)) if x != y), min(len(ids), len(want)))
        prefix += match
        if first_error is None and ids != want:
            first_error = {"concurrency": k[0], "repeat": k[1], "key": k[2], "first_divergent_position": match}
    rates, base = summary(raw), summary(reference)
    gains = {c: 100 * (v["tps"] / base[c]["tps"] - 1) for c, v in rates.items()}
    # Require separation across repeats too. This is an operational margin, not a confidence interval.
    clear = all(min(v["trial_tps"]) > (1 + gain / 100) * max(base[c]["trial_tps"]) for c, v in rates.items())
    return {"exact": mismatched == 0, "mismatched_requests": mismatched, "scored_requests": len(expected),
            "matched_prefix_tokens": prefix, "expected_tokens": sum(map(len, expected.values())),
            "reference_unstable_requests": unstable, "first_error": first_error, "gain_pct": gains,
            "cleared_margin": clear, "candidate": rates, "reference": base}


def judge(run, cfg, split, raw, reference, deadline):
    result = compare(raw, reference, cfg["gain_pct"])
    if "quality.py" not in cfg.get("frozen_files", {}):
        result["quality_passed"] = result["exact"] and not result["reference_unstable_requests"]
        return result
    args = ["docker", "run", "--rm", "-i", "--network", "none", "--label", "gb10infer.rsi="+cfg["id"],
            *cfg["model_args"], *mount(run / "quality.py", "/quality.py"), "-e", "HF_HUB_OFFLINE=1",
            "--entrypoint", "python3", cfg["reference_image"], "-IB", "/quality.py"]
    payload = {"model_path": cfg["model_path"], "rows": read(run / f"{split}.json"),
               "candidate": raw["waves"], "reference": reference["waves"]}
    try:
        verdict = json.loads(cmd(args, data=json.dumps(payload), timeout=remaining(deadline)))
    finally:
        remove_owned(cfg)
    if not isinstance(verdict, dict) or type(verdict.get("passed")) is not bool or not isinstance(verdict.get("metrics"), dict):
        raise ValueError("quality grader must return a JSON object with boolean passed and object metrics")
    result.update(quality_passed=verdict["passed"], quality_metrics=verdict["metrics"])
    return result


def profile(run, cfg, trial, deadline):
    label = trial / "profile.log"
    if os.access(trial / "snapshot/serve", os.X_OK):
        raise ValueError("this revision owns its HTTP process; the in-process Torch profiler applies to engine.py")
    args = ["docker", "run", "--rm", "-i", "--name", docker_name(cfg, "profile"), *container_args(cfg),
            *candidate_args(cfg, trial / "snapshot", run / "harness"), "-B", "/frozen/probe.py"]
    print(f"Profiling round {trial.name} decode separately", flush=True)
    try:
        p = sp.run(args, input=json.dumps(read(run / "quick.json")[0]), capture_output=True, text=True,
                   timeout=remaining(deadline))
        label.write_text(p.stderr)
        if p.returncode:
            raise RuntimeError(f"profiler exited {p.returncode}, see {label}")
        save(trial / "profile.json", json.loads(p.stdout.strip().splitlines()[-1]))
    finally:
        remove_owned(cfg)


def evaluate(run, cfg, state, baseline, deadline):
    n = state["pending"]
    trial = rounddir(run, n)
    previous = state["best"]
    try:
        raw = measure(run, cfg, "quick", trial, deadline, trial)
    except TimeoutError:
        raise
    except Exception as exc:
        log = trial / "quick-server.log"
        tail = log.read_text(errors="replace")[-3200:] if log.exists() else ""
        decision = {"status": "error", "reason": str(exc)+"\n"+tail}
    else:
        comparison = judge(run, cfg, "quick", raw, baseline, deadline)
        if not comparison["quality_passed"]:
            status = "incorrect"
        elif previous is None:
            status = "bootstrap"
        else:
            parent = read(rounddir(run, previous) / "quick.json")
            status = "improved" if compare(raw, parent, cfg["gain_pct"])["cleared_margin"] else "discarded"
        decision = {"status": status, "vs_vllm": comparison}
        if status in ("improved", "bootstrap"):
            state["best"] = n
    save(trial / "decision.json", decision)
    state["pending"] = None
    save(run / "state.json", state)
    print(f"Round {n}: {decision['status']}", flush=True)
    if "vs_vllm" in decision:
        result = decision["vs_vllm"]
        rates = ", ".join(f"C{c} {s['tps']:.2f} t/s" for c, s in result["candidate"].items())
        print(f"{rates}; {result['mismatched_requests']}/{result['scored_requests']} output sequences differ", flush=True)
    if state["best"] == n or (decision["status"] == "incorrect" and not previous):
        try:
            profile(run, cfg, trial, deadline)
        except Exception as exc:
            print(f"Profile unavailable: {exc}", flush=True)
    return decision


def verify(run, cfg, state, deadline):
    n = state["best"]
    if n is None:
        raise ValueError("no candidate has passed development correctness")
    if state["holdout"] and state["holdout"]["round"] != n:
        raise ValueError("held-out data already used for a different revision; initialize a new campaign")
    if state["holdout"] and "confirmed" in state["holdout"]:
        return
    # Seal even if interrupted so only this exact revision can retry the final evaluation.
    state["holdout"] = {"round": n}
    save(run / "state.json", state)
    trial = rounddir(run, n)
    quick = read(trial / "decision.json")["vs_vllm"]
    folder = run / "reference"
    after = folder / "after"
    after.mkdir(exist_ok=True)
    first = measure(run, cfg, "holdout", folder, deadline)
    candidate = measure(run, cfg, "holdout", trial, deadline, trial)
    last = measure(run, cfg, "holdout", after, deadline)
    checks = [judge(run, cfg, "holdout", candidate, ref, deadline) for ref in (first, last)]
    report = {"comparisons": checks, "passed": all(c["quality_passed"] and c["cleared_margin"] for c in checks)}
    quick_passed = quick.get("quality_passed", quick["exact"] and not quick.get("reference_unstable_requests", 0))
    state["holdout"]["confirmed"] = bool(report["passed"] and quick_passed and quick["cleared_margin"])
    save(trial / "holdout-comparison.json", report)
    save(run / "state.json", state)
    print(f"Confirmed win on both splits: {state['holdout']['confirmed']}", flush=True)


def status(run):
    state = read(run / "state.json")
    out = {**state, "run": str(run)}
    ref = run / "reference/quick.json"
    if ref.exists():
        raw = read(ref)
        out.update(vllm_version=raw["version"], vllm_quick=summary(raw))
    if state["best"]:
        trial = rounddir(run, state["best"])
        out["best_engine"] = str(trial / "engine")
        out["best_commit"] = read(trial / "revision.json")["commit"]
        out["best_quick"] = read(trial / "decision.json")["vs_vllm"]
    if state["rounds"]:
        last = rounddir(run, state["rounds"]) / "decision.json"
        out["last_trial"] = read(last) if last.exists() else "in progress or interrupted"
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("init", "run", "propose", "baseline", "profile", "verify", "status"):
        q = sub.add_parser(name)
        q.add_argument("run", type=Path)
        if name == "init":
            config_args(q)
        elif name != "status":
            q.add_argument("--minutes", type=positive, default=60)
            if name in ("propose", "run"):
                q.add_argument("--agent-command", type=argv_json, default=DEFAULT_AGENT)
            if name == "run":
                q.add_argument("--rounds", type=positive, help="maximum trials for this invocation")
            if name == "profile":
                q.add_argument("--round", type=positive, required=True)
    a = p.parse_args()
    a.run = a.run.expanduser().resolve()
    if a.action == "init":
        return init(a)
    frozen = a.run / "supervisor.py"
    if frozen.is_file() and file_hash(frozen) != file_hash(Path(__file__)):
        cfg = read(a.run / "config.json")
        if file_hash(frozen) != cfg["frozen_files"]["supervisor.py"]:
            raise ValueError("campaign supervisor digest mismatch")
        os.execv(sys.executable, [sys.executable, str(frozen), *sys.argv[1:]])
    if a.action == "status":
        return status(a.run)
    deadline = time.monotonic() + 60*a.minutes
    run = a.run
    with lock(run / "run.lock"):
        cfg, state = read(run / "config.json"), read(run / "state.json")
        check(run, cfg)
        recover(run, state)
        if a.action == "propose":
            if state["holdout"]:
                raise ValueError("held-out campaign is sealed")
            return propose(run, cfg, state, a.agent_command, deadline)
        locks = DATA / "rsi-locks"
        locks.mkdir(parents=True, exist_ok=True)
        with lock(locks / (cfg["hardware"].split(",")[0]+".lock")):
            remove_owned(cfg)
            if a.action == "profile":
                trial = rounddir(run, a.round)
                if not (trial / "quick.json").exists():
                    raise ValueError("no completed development measurement for this round")
                snapshot(trial)
                return profile(run, cfg, trial, deadline)
            if a.action == "verify" or (a.action == "run" and state["holdout"]):
                return verify(run, cfg, state, deadline)
            ref = run / "reference/quick.json"
            baseline = read(ref) if ref.exists() else measure(run, cfg, "quick", ref.parent, deadline)
            if a.action == "baseline":
                return
            completed = failures = 0
            while a.rounds is None or completed < a.rounds:
                remaining(deadline)
                if state["pending"] is None:
                    try:
                        propose(run, cfg, state, a.agent_command, deadline)
                    except EditorFailure as error:
                        completed += 1
                        failures += 1
                        print(f"Editor failed: {error}", flush=True)
                        if failures >= 3:
                            raise
                        continue
                failures = 0
                decision = evaluate(run, cfg, state, baseline, deadline)
                completed += 1
                if (state["best"] and decision.get("vs_vllm", {}).get("cleared_margin")
                        and state["best"] == state["rounds"]):
                    verify(run, cfg, state, deadline)
                    break


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except (OSError, ValueError, RuntimeError, sp.TimeoutExpired) as error:
        sys.exit(str(error))
