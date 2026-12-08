"""Time Python vs one C++ loop submitting the same real, deterministic target verification graph."""

import argparse
import ctypes
import json
from pathlib import Path
import statistics
import subprocess
from tempfile import TemporaryDirectory
import time

import torch
from torch.utils.cpp_extension import CUDA_HOME

from gb10infer import Engine
from gb10infer.cache import Batch


def native_loop(directory):
    source = directory / "submit.cpp"
    library = directory / "submit.so"
    source.write_text("""
#include <cuda_runtime_api.h>
extern "C" int submit(cudaGraphExec_t graph, cudaStream_t stream, int count) {
    for (int i = 0; i < count; ++i) {
        cudaError_t status = cudaGraphLaunch(graph, stream);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}
""")
    cuda = Path(CUDA_HOME)
    subprocess.run(["c++", "-O3", "-shared", "-fPIC", str(source), "-I", str(cuda / "include"),
                    "-L", str(cuda / "lib64"), "-lcudart", "-o", str(library)], check=True)
    submit = ctypes.CDLL(str(library)).submit
    submit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    submit.restype = ctypes.c_int
    return submit


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--extension", type=Path)
    p.add_argument("--fp8", choices=("off", "linear"), default="off")
    p.add_argument("--defer-gdn", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    count, rounds = 6, 7
    e = Engine(a.model, max_model_len=16, max_seqs=8, mtp_depth=2, extension=a.extension,
               fp8=a.fp8, defer_gdn=a.defer_gdn)
    report = {"submissions_per_round": count, "rounds": rounds, "model": a.model.name, "fp8": a.fp8,
              "defer_gdn": a.defer_gdn, "cases": {}}
    try:
        with TemporaryDirectory() as temp:
            native = native_loop(Path(temp))
            slots = [e.cache.acquire(16) for _ in range(8)]
            for size in (1, 8):
                batch = Batch(e.cache, [(slot, 0, 3, True) for slot in slots[:size]])
                ids = torch.arange(3 * size, device=e.device)
                e.runner.forward(ids, batch)
                output = e.runner.forward(ids, batch)
                expected = output.clone()
                graph = e.runner.graphs[(False, size, 3, True, 1)][0]
                handle = graph.raw_cuda_graph_exec()
                stream = torch.cuda.current_stream().cuda_stream
                results = {"python": [], "cpp": []}
                for rep in range(rounds):
                    for mode in (("python", "cpp") if rep % 2 == 0 else ("cpp", "python")):
                        torch.cuda.synchronize()
                        w = time.perf_counter_ns()
                        c = time.thread_time_ns()
                        if mode == "python":
                            for _ in range(count):
                                graph.replay()
                        else:
                            status = native(handle, stream, count)
                            if status:
                                raise RuntimeError(f"cudaGraphLaunch failed with {status}")
                        cpu = time.thread_time_ns() - c
                        torch.cuda.synchronize()
                        wall = time.perf_counter_ns() - w
                        if not torch.equal(output, expected):
                            raise ValueError("graph replay changed the verification output")
                        results[mode].append({"enqueue_thread_us": cpu / count / 1e3,
                                              "wall_ms": wall / count / 1e6})
                report["cases"][size] = results
                print(size, {k: {i: statistics.median(x[i] for x in v) for i in v[0]}
                             for k, v in results.items()}, flush=True)
        a.output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        e.close()


if __name__ == "__main__":
    main()
